"""CHarter (Clone Hero + charter): turns an audio file into a playable Clone Hero chart."""

VERSION = "1.0.0"
GITHUB_REPO = "amijaysiegel1-cell/CHarter"          # the Studio checks its releases and says when a newer release is out
CHARTER_NAME = "CHarter (auto)"
# charts credited to any of these were made by this app (it was called Quick Charter before 2026-12-08)
AUTO_CHARTERS = ("CHarter (auto)", "Quick Charter")


def is_auto(charter):
    return any(n.lower() in (charter or "").lower() for n in AUTO_CHARTERS)
