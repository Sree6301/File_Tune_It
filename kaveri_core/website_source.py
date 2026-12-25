"""Reads public web pages so an assistant can answer from them.

The address comes from a user, so every connection (redirects included) goes only to a public
IP address that was checked first, and is made to that same IP. Internal addresses are refused.
"""
from __future__ import annotations

import ipaddress
import re
import socket
import urllib.robotparser
from html.parser import HTMLParser
from urllib.parse import urldefrag, urljoin, urlsplit

import urllib3

AGENT = "KaveriAI-Reader/1.0 (+https://kaveriai.in)"
MAX_BYTES = 2 * 1024 * 1024
MAX_PAGES = 10
_SKIP = {"script", "style", "noscript", "svg", "template", "iframe", "nav", "footer", "form", "head"}
_BLOCK = {"p", "div", "li", "br", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "td", "th", "dt", "dd", "table", "ul", "ol"}
_VOID = {"br", "img", "input", "meta", "link", "hr"}


class SiteError(Exception):
    """A plain message that can be shown to the user."""


def _public_ip(host: str, port: int) -> str:
    try:
        found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        raise SiteError("This website was not found. Check the spelling of the address.") from None
    ips = [ipaddress.ip_address(f[4][0].split("%")[0]) for f in found]
    for ip in ips:
        real = getattr(ip, "ipv4_mapped", None) or ip
        if not real.is_global or real.is_multicast:
            raise SiteError("This address is not a public website.")
    return str(next((ip for ip in ips if ip.version == 4), ips[0]))


def _get(url: str) -> tuple[int, str, str, bytes]:
    """(status, final url, content type, body), following at most 4 checked redirects."""
    for _ in range(5):
        parts = urlsplit(url)
        try:
            port = parts.port or (443 if parts.scheme == "https" else 80)
        except ValueError:
            raise SiteError("Write a full website address, like https://example.com.") from None
        if parts.scheme not in ("http", "https") or not parts.hostname or port not in (80, 443) or parts.username:
            raise SiteError("Write a full website address, like https://example.com.")
        ip = _public_ip(parts.hostname, port)
        options = {"timeout": urllib3.Timeout(connect=5, read=10), "retries": False}
        pool = (urllib3.HTTPSConnectionPool(ip, port, server_hostname=parts.hostname, assert_hostname=parts.hostname, **options)
                if parts.scheme == "https" else urllib3.HTTPConnectionPool(ip, port, **options))
        path = (parts.path or "/") + ("?" + parts.query if parts.query else "")
        try:
            r = pool.request("GET", path, headers={"Host": parts.hostname, "User-Agent": AGENT, "Accept": "text/html,text/plain"},
                             redirect=False, preload_content=False)
            if r.status in (301, 302, 303, 307, 308) and r.headers.get("Location"):
                url = urljoin(url, r.headers["Location"])
                continue
            body = r.read(MAX_BYTES + 1, decode_content=True)
            if len(body) > MAX_BYTES:
                raise SiteError("This page is larger than 2 MB.")
            return r.status, url, (r.headers.get("Content-Type") or "").lower(), body
        except urllib3.exceptions.HTTPError as exc:
            raise SiteError("The website did not answer safely. Its security certificate may be broken." if "ertificate" in str(exc) or "SSL" in str(exc)
                            else "The website did not answer in time.") from None
        finally:
            pool.close()
    raise SiteError("This address redirects too many times.")


class _Page(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.links: list[str] = []
        self.menu_links: list[str] = []
        self.title = ""
        self._skip: list[str] = []
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                (self.menu_links if self._skip else self.links).append(href)
        if tag == "title":
            self._in_title = True
        if tag in _SKIP and tag not in _VOID:
            self._skip.append(tag)
        elif tag in _BLOCK:
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        if tag in self._skip:
            while self._skip and self._skip.pop() != tag:
                pass
        elif tag in _BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if self._in_title and not self.title:
            self.title = data.strip()[:120]
        elif not self._skip:
            self.out.append(data)

    def text(self) -> str:
        lines = [re.sub(r"\s+", " ", ln).strip() for ln in "".join(self.out).split("\n")]
        return "\n".join(ln for ln in lines if ln)


def _same_site(a: str, b: str) -> bool:
    def host(u: str) -> str:
        return (urlsplit(u).hostname or "").removeprefix("www.")
    return host(a) == host(b)


def read_site(address: str, pages: int = 5) -> list[dict[str, str]]:
    """Home page: read it and pages it links to, up to `pages`. Any other address: read only that page."""
    address = address.strip()
    if "://" not in address:
        address = "https://" + address
    pages = max(1, min(pages, MAX_PAGES))
    status, first, kind, body = _get(address)
    if status in (401, 403, 429):
        raise SiteError("This website does not allow automatic reading. Copy the text into a file and upload it instead.")
    if status != 200:
        raise SiteError(f"The website answered with error {status}.")
    if not re.fullmatch(r"/?([a-z]{2}(-[a-z]{2})?/?)?((index|home)\.\w+)?", urlsplit(first).path, re.I):
        pages = 1

    robots = urllib.robotparser.RobotFileParser()
    try:
        r_status, _, _, r_body = _get(urljoin(first, "/robots.txt"))
        robots.parse(r_body.decode("utf-8", "replace").splitlines() if r_status == 200 else [])
    except SiteError:
        robots.parse([])
    if not robots.can_fetch(AGENT, first):
        raise SiteError("The owner of this website has asked automatic readers not to read this page.")

    out: list[dict[str, str]] = []
    queue, seen, texts = [first], {first.rstrip("/")}, set()
    while queue and len(out) < pages:
        url = queue.pop(0)
        if url != first:
            try:
                status, final, kind, body = _get(url)
            except SiteError:
                continue
            if status != 200 or not _same_site(final, first):
                continue
        if "html" not in kind and "text/plain" not in kind:
            if url == first:
                raise SiteError("This address is not a web page. Download the file and upload it instead.")
            continue
        charset = re.search(r"charset=([\w-]+)", kind)
        try:
            html = body.decode(charset.group(1) if charset else "utf-8", "replace")
        except LookupError:
            html = body.decode("utf-8", "replace")
        page = _Page()
        page.feed(html if "html" in kind else "<p>" + html.replace("<", "&lt;") + "</p>")
        text = page.text()
        if len(text) >= 40 and text not in texts:
            texts.add(text)
            out.append({"url": url, "title": page.title, "text": text})
        for link in page.links + page.menu_links:  # links in the text say more than menu links
            link = urldefrag(urljoin(url, link))[0]
            key = link.rstrip("/")
            if (link.startswith("http") and key not in seen and len(seen) < 60 and _same_site(link, first)
                    and not re.search(r"\.(pdf|jpe?g|png|gif|webp|zip|mp4|docx?|xlsx?|css|js|xml)$", urlsplit(link).path, re.I)
                    and robots.can_fetch(AGENT, link)):
                seen.add(key)
                queue.append(link)
    if not out:
        raise SiteError("No readable text was found. The website may build its pages with JavaScript, which Kaveri cannot read.")
    return out
