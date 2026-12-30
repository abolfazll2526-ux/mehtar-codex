# MEHTAR Engine Workspace

Private source workspace. Do not publish customer files, raw media, model weights, access tokens, credentials, or generated audio/video. Keep immutable source packages and media in the authorized Drive storage.

## Layout

- `director/`: autonomous director / rush intelligence; Astra rebuild through 0.2.1-rc0.
- `color-core/`: independent color science rebuild, chapters 1–2; NOT_READY.
- `vision/`: precision rotoscopy, depth, and 3D camera engine; pilot, not integrated.

## Migration state

Source import is pending. The archive register below is a handoff, not imported code or independently validated builds. Determine archive structure, verify SHA-256, and import only source, contracts, tests, configuration without secrets, dependency locks, and sanitized reports. Preserve original archives and distinguish reported tests from new execution. Never import private rushes, voice clips, proxy videos, evidence images, cached models, generated HTML with embedded audio, or machine environment/credentials.

## Workflow

Use separate branches `astra/director-phase-*`, `claude/audit-*` and `astra/color-*`. Make immutable commits and version checkpoints; do not overwrite the other model's work. Independent checks and owner review precede merges. Store test status, known failures, source archive SHA, and next step in each engine's STATUS.md. Use synthetic fixtures for normal CI; real evidence stays private and is assessed separately.

## Verified archive references

- Director recovery material and 105-rule standard: https://drive.google.com/file/d/1e3n7hvh-oqOXduQIVipy1pjH-yOXX-5M/view
- Director phase 0: https://drive.google.com/file/d/1L1J_ZGhLJqjYaXxyC5ch_6M2t7-BAFXJ/view
- Director phase 1: https://drive.google.com/file/d/1qprHzgQZ9u4ctmsVMdiw9AbyxFrTfe-h/view
- Director phase 2: https://drive.google.com/file/d/1akI1mVbiXcXuK-Uh343y5-0IWT9AoCzT/view
- Director phase 2.1: https://drive.google.com/file/d/1DjE14kQo8hvb1vy8DaiQd0ZoXq5Wyujb/view (SHA-256 `20fc90e8c3038ff76f12a808c00d7f034c87306b7b743514d398673498de8ac5`)
- Color recovery roadmap: https://drive.google.com/file/d/17ZS8rFBfr-yZOekeSv-6Sekb0sde48TC/view
- Astra color rebuild: https://drive.google.com/file/d/1wm1LJ2ijZXPpDPRbH2dWaqZGTpEFOn2T/view (SHA-256 `5fb3fccc88e5cc3cc60e676db4cc5928549205d1ad5e46822d0d1101024db484`)
- Claude independent color prototype (NOT_READY): https://drive.google.com/file/d/1OMgKSwg7LVQj9eFJLNVnL2tAvLt3LXeV/view
- Vision CPU 0.2 pilot: https://chatgpt.com/library?file_id=libfile_50b32fee3bd48191b18a5eb2045fe4c4&account_id=personal

Owner taste plus MEHTAR standard governs artistic review; client approval alone is not the benchmark.
