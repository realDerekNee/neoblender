# Security Policy

## Supported Versions

Security fixes are applied to the active development branch (`v0.2-dev`) and future release branches.

| Version | Supported |
| :--- | :---: |
| `v0.2-dev` (active) | Yes |
| `v0.1.x` | No |

## Threat Model Considerations

NeoBlender executes user- or agent-supplied DSL scripts, reads/writes local asset files (`.glb`, `.obj`, `.stl`, `.3mf`, `.usda`, `.blend`), and optionally communicates with a local headless Blender worker over a Unix domain socket.

Key areas of security interest include:
- Out-of-bounds memory access or panics when parsing untrusted `.glb`, `.obj`, `.stl`, or `.hb` inputs
- Command injection or path traversal in the CLI, HTTP server (`neoblender serve`), MCP server (`neoblender mcp`), or Blender bridge (`neoblender_bridge/`)
- Unsafe FFI or Metal shader/buffer bounds issues in `neoblender-render`

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report suspected vulnerabilities privately using **GitHub Security Advisories** (Repository -> *Security* -> *Advisories* -> *Report a vulnerability*) or contact the maintainers directly. Include:
1. A clear description of the vulnerability and its potential impact.
2. Minimal reproduction steps or a proof-of-concept `.hb` / asset file.
3. The affected commit hash and operating system / architecture.

We aim to acknowledge reports within 48 hours and provide a remediation timeline within 7 days.
