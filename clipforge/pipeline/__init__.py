"""From one detected moment to a finished clip.

process.py runs the steps in order: transcribe.py (words), window.py (first
cut), quality.py (dull footage), rank.py (the AI triage and judge), proof.py
(checks the judge's claims), look.py (what must stay visible) and package.py
(title, hook, caption). taste.py holds what was learned from the owner."""
