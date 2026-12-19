# Security Policy

## Security Model

PlugBlend parses `.blend` files **100% client-side in pure TypeScript** (or inside your own Node.js process):
- Zero execution of Blender Python scripts embedded inside `.blend` files (`Text` / driver scripts are never evaluated).
- Zero local `blender` binary spawning or external server uploads.
- Strict bounds checks on binary block offsets, SDNA field reads, and recursive `IDProperty` depth limits.

## Supported Versions

| Version | Supported |
| :--- | :---: |
| `1.x` | Yes |

## Reporting a Vulnerability

If you discover a security issue (such as a maliciously crafted `.blend` causing an out-of-memory DoS, prototype pollution in `IDProperty` decoding, or XSS in the Playground demo), please report it privately via **GitHub Security Advisories** (`https://github.com/HighlyK/plugblend/security/advisories/new`) or email **opmiraku@gmail.com** rather than opening a public issue.
