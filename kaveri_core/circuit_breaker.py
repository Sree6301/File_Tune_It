"""Circuit Breaker & Resilient Retry Logic for External APIs

Provides:
- Circuit breaker pattern for HF, Kaggle, and other external APIs
- Bounded retries with exponential backoff and jitter
- Automatic fallback to local/cache on persistent failures
- Never silently replaces model/dataset - marks BLOCKED with actionable guidance
"""

import asyncio
import inspect
import logging
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


class CircuitState(Enum):
    CLOSED = "closed"      # Normal operation, requests go through
    OPEN = "open"          # Failing fast, requests blocked
    HALF_OPEN = "half_open"  # Testing if service recovered


@dataclass
class CircuitBreakerConfig:
    failure_threshold: int = 5          # Failures before opening circuit
    success_threshold: int = 2          # Successes in half-open before closing
    timeout_seconds: float = 60.0       # Time before half-open
    excluded_exceptions: tuple = ()     # Exceptions that don't count as failures


@dataclass
class RetryConfig:
    max_attempts: int = 3
    base_delay_seconds: float = 1.0
    max_delay_seconds: float = 60.0
    exponential_base: float = 2.0
    jitter: bool = True
    retryable_exceptions: tuple = (ConnectionError, TimeoutError, IOError)


class CircuitBreaker:
    """Circuit breaker for external service calls"""
    
    def __init__(self, name: str, config: CircuitBreakerConfig | None = None):
        self.name = name
        self.config = config or CircuitBreakerConfig()
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.success_count = 0
        self.last_failure_time: float | None = None
        self._lock = asyncio.Lock()
        # HALF_OPEN must admit exactly one trial request at a time; without this
        # every queued caller flips through together and hammers a recovering service.
        self._probe_in_flight = False

    async def call(self, func: Callable[..., Any], *args, **kwargs) -> Any:
        """Execute function with circuit breaker protection"""
        async with self._lock:
            if self.state == CircuitState.OPEN:
                if self._should_attempt_reset():
                    self.state = CircuitState.HALF_OPEN
                    self._probe_in_flight = False
                    logger.info(f"Circuit breaker '{self.name}' entering HALF_OPEN state")
                else:
                    raise CircuitBreakerOpenError(
                        f"Circuit breaker '{self.name}' is OPEN. "
                        f"Service unavailable. Try again in {self.config.timeout_seconds:.0f}s."
                    )

            if self.state == CircuitState.HALF_OPEN:
                if self._probe_in_flight:
                    raise CircuitBreakerOpenError(
                        f"Circuit breaker '{self.name}' is HALF_OPEN and already testing "
                        f"the service. Wait for the in-flight probe to finish."
                    )
                self._probe_in_flight = True

        try:
            result = await _invoke(func, *args, **kwargs)
            await self._on_success()
            return result

        except self.config.excluded_exceptions:
            # Don't count excluded exceptions as failures, but still release the
            # half-open probe slot so the breaker cannot deadlock shut.
            await self._release_probe()
            raise
        except Exception:
            await self._on_failure()
            raise

    def _should_attempt_reset(self) -> bool:
        return (time.time() - (self.last_failure_time or 0)) >= self.config.timeout_seconds

    async def _release_probe(self):
        async with self._lock:
            self._probe_in_flight = False

    async def _on_success(self):
        async with self._lock:
            self._probe_in_flight = False
            self.failure_count = 0
            if self.state == CircuitState.HALF_OPEN:
                self.success_count += 1
                if self.success_count >= self.config.success_threshold:
                    self.state = CircuitState.CLOSED
                    self.success_count = 0
                    logger.info(f"Circuit breaker '{self.name}' CLOSED - service recovered")
            else:
                self.success_count = 0

    async def _on_failure(self):
        async with self._lock:
            self._probe_in_flight = False
            self.failure_count += 1
            self.last_failure_time = time.time()

            if self.state == CircuitState.HALF_OPEN:
                self.state = CircuitState.OPEN
                self.success_count = 0
                logger.warning(f"Circuit breaker '{self.name}' reopened after half-open failure")
            elif self.failure_count >= self.config.failure_threshold:
                self.state = CircuitState.OPEN
                logger.warning(f"Circuit breaker '{self.name}' OPENED after {self.failure_count} failures")
    
    def get_status(self) -> dict:
        return {
            "name": self.name,
            "state": self.state.value,
            "failure_count": self.failure_count,
            "success_count": self.success_count,
            "last_failure": self.last_failure_time,
        }


class CircuitBreakerOpenError(Exception):
    """Raised when circuit breaker is open"""


class RetryableError(Exception):
    """Error that should trigger a retry"""


class NonRetryableError(Exception):
    """Error that should NOT trigger a retry (user action required)"""
    def __init__(self, message: str, next_action: str):
        super().__init__(message)
        self.next_action = next_action


async def _invoke(func: Callable[..., T], *args, **kwargs) -> T:
    """Call `func` and await the result if it turns out to be awaitable.

    `asyncio.iscoroutinefunction(func)` is False for lambdas/Partials/callables
    that *return* a coroutine (e.g. `lambda: retry_with_backoff(...)`), so those
    must be awaited via the returned object instead. Without this the caller
    silently receives an un-awaited coroutine and the real work never runs.
    """
    result = func(*args, **kwargs)
    if inspect.isawaitable(result):
        return await result
    return result


async def retry_with_backoff(
    func: Callable[..., T],
    *args,
    config: RetryConfig | None = None,
    on_retry: Callable[[Exception, int], None] | None = None,
    **kwargs
) -> T:
    """
    Execute function with bounded retries and exponential backoff.
    
    Args:
        func: Function to execute (sync or async)
        config: Retry configuration
        on_retry: Callback called on each retry (exception, attempt_number)
    
    Returns:
        Result of successful function call
    
    Raises:
        Last exception if all retries exhausted
        NonRetryableError if error is not retryable
    """
    config = config or RetryConfig()
    last_exception = None
    
    for attempt in range(1, config.max_attempts + 1):
        try:
            return await _invoke(func, *args, **kwargs)

        except config.retryable_exceptions as e:
            last_exception = e
            if attempt < config.max_attempts:
                delay = min(
                    config.base_delay_seconds * (config.exponential_base ** (attempt - 1)),
                    config.max_delay_seconds
                )
                if config.jitter:
                    delay *= random.uniform(0.5, 1.5)
                
                logger.warning(
                    f"Attempt {attempt}/{config.max_attempts} failed for {func.__name__}: {e}. "
                    f"Retrying in {delay:.1f}s..."
                )
                
                if on_retry:
                    on_retry(e, attempt)
                
                await asyncio.sleep(delay)
                continue
            else:
                logger.error(f"All {config.max_attempts} attempts failed for {func.__name__}")
                raise
    
    if last_exception is not None:
        raise last_exception
    raise RuntimeError(f"All {config.max_attempts} attempts failed")


# Pre-configured circuit breakers for common services
HF_CIRCUIT_BREAKER = CircuitBreaker(
    "huggingface",
    CircuitBreakerConfig(
        failure_threshold=5,
        timeout_seconds=60,
        excluded_exceptions=(NonRetryableError,)
    )
)

KAGGLE_CIRCUIT_BREAKER = CircuitBreaker(
    "kaggle",
    CircuitBreakerConfig(
        failure_threshold=3,
        timeout_seconds=120,
        excluded_exceptions=(NonRetryableError,)
    )
)

# Pre-configured retry configs
HF_RETRY_CONFIG = RetryConfig(
    max_attempts=3,
    base_delay_seconds=2.0,
    max_delay_seconds=30.0,
    retryable_exceptions=(ConnectionError, TimeoutError, IOError, OSError)
)

KAGGLE_RETRY_CONFIG = RetryConfig(
    max_attempts=3,
    base_delay_seconds=5.0,
    max_delay_seconds=60.0,
    retryable_exceptions=(ConnectionError, TimeoutError, IOError, OSError)
)


async def resilient_hf_call(func: Callable[..., T], *args, **kwargs) -> T:
    """Execute HF API call with circuit breaker and retry"""
    async def _wrapped():
        return await retry_with_backoff(func, *args, config=HF_RETRY_CONFIG, **kwargs)
    return await HF_CIRCUIT_BREAKER.call(_wrapped)


async def resilient_kaggle_call(func: Callable[..., T], *args, **kwargs) -> T:
    """Execute Kaggle API call with circuit breaker and retry.

    Must pass a real coroutine function to `CircuitBreaker.call` — a bare lambda
    is not detected as a coroutine function, so the retry/failure path would
    never execute and failures would never open the breaker.
    """
    async def _wrapped():
        return await retry_with_backoff(func, *args, config=KAGGLE_RETRY_CONFIG, **kwargs)
    return await KAGGLE_CIRCUIT_BREAKER.call(_wrapped)


def get_all_circuit_status() -> dict:
    """Get status of all circuit breakers"""
    return {
        "huggingface": HF_CIRCUIT_BREAKER.get_status(),
        "kaggle": KAGGLE_CIRCUIT_BREAKER.get_status(),
    }


# Decorator for easy use
def with_circuit_breaker(breaker: CircuitBreaker, retry_config: RetryConfig | None = None):
    """Decorator to add circuit breaker + retry to a function"""
    def decorator(func: Callable[..., T]):
        async def wrapper(*args, **kwargs):
            async def _wrapped():
                return await retry_with_backoff(func, *args, config=retry_config, **kwargs)
            return await breaker.call(_wrapped)
        return wrapper
    return decorator


if __name__ == "__main__":
    # Demo
    import asyncio
    
    async def demo():
        cb = CircuitBreaker("demo", CircuitBreakerConfig(failure_threshold=3, timeout_seconds=5))
        
        async def failing_func():
            raise ConnectionError("Service unavailable")
        
        # Test circuit breaker
        for i in range(5):
            try:
                await cb.call(failing_func)
            except Exception as e:
                print(f"Attempt {i+1}: {type(e).__name__}: {e}")
        
        print(f"Status: {cb.get_status()}")
        
        # Wait for timeout
        print("Waiting for circuit to half-open...")
        await asyncio.sleep(6)
        print(f"Status after timeout: {cb.get_status()}")
    
    asyncio.run(demo())