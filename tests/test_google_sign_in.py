"""A password set before the owner proved the address must stop working at the first Google sign-in."""
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "kaveri_core"))
import supabase_admin  # noqa: E402


class Reply:
    def __init__(self, data, status=200):
        self.data, self.status_code, self.ok = data, status, status < 400

    def json(self):
        return self.data


@pytest.fixture
def supabase(monkeypatch):
    state = {"exists": True, "proven": False, "passwords": [], "put_status": 200}

    def send(method, path, body):
        if path.endswith("/admin/users"):
            if state["exists"]:
                return Reply({"error_code": "email_exists"}, 422)
            state["exists"] = True
            return Reply({"id": "u1"})
        if path.endswith("generate_link"):
            return Reply({"id": "u1", "app_metadata": {"owner_proven": state["proven"]}, "hashed_token": "t", "verification_type": "magiclink"})
        if method == "PUT":
            if state["put_status"] == 200:
                state["proven"] = body["app_metadata"]["owner_proven"]
                state["passwords"].append(body["password"])
            return Reply({}, state["put_status"])
        return Reply({})

    monkeypatch.setattr(supabase_admin, "_send", send)
    return state


def test_an_unproven_password_is_replaced_once(supabase):
    assert supabase_admin.sign_in_ticket("a@example.com") == ("t", "magiclink", True)
    assert supabase_admin.sign_in_ticket("a@example.com") == ("t", "magiclink", False)
    assert len(supabase["passwords"]) == 1


def test_a_new_google_account_has_no_old_password_to_report(supabase):
    supabase["exists"] = False
    assert supabase_admin.sign_in_ticket("a@example.com")[2] is False


def test_sign_in_stops_when_the_password_cannot_be_replaced(supabase):
    supabase["put_status"] = 500
    with pytest.raises(supabase_admin.SupabaseError):
        supabase_admin.sign_in_ticket("a@example.com")
