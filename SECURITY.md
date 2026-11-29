# Security Policy

If you discover a suspected credential leak, arbitrary file access, or code-execution issue, do not post secrets, personal information, exploit details, or real data in public issues, discussions, or pull requests.

This project does not yet have a dedicated security email address or private vulnerability inbox. Please request a private reporting channel through the repository owner's GitHub contact first; if unavailable, open a minimal issue titled to request a private security reporting channel without including any vulnerability details. Once maintainers provide a private channel, share the affected version, impact, a synthetic reproduction, redacted logs, and suggested fixes. Do not assume GitHub Private Vulnerability Reporting is enabled.

Factor Python modules, models, and caches must come from trusted sources; the examples are not a sandbox for running untrusted code. Suspected leaked credentials should be revoked and rotated immediately by the credential owner, as deleting a file from the working tree does not purge it from Git history.

No security fix SLA or supported-version guarantee is currently provided. Maintainers should confirm an active private channel and support policy before general public rollout.
