# Security Assistant For Hermes

`security-assistant-for-hermes` is a security protection plugin provided by Alibaba Cloud, delivering comprehensive security protection for the Hermes Agent lifecycle.

## Core Features

- **LLM Request/Response Detection**: Automatically intercepts requests sent to and responses received from large language models for security auditing
- **Tool Call Security Audit**: Performs security checks before and after tool execution to prevent malicious tool calls and sensitive data leakage
- **Intelligent Degradation**: Automatically allows operations through (fail-open) when the security service is unavailable, ensuring business continuity

## Compatibility

Requires Hermes >= `0.6.0`.

> **Note**: Tool Call security audit capability requires Hermes >= `0.10.0`.

## Quick Start

Visit the Alibaba Cloud AI Security Guard Console to obtain the Hermes runtime protection plugin. This plugin is powered by the Qwen moderation model, providing full-stack real-time protection against risks such as prompt injection, data leakage, and tool abuse — making security the most solid foundation for your AI applications.

Restart the Gateway after enabling the plugin to take effect.

## Configuration

All configuration is set via environment variables (written to `~/.hermes/.env`):

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `INSTALL_KEY` | Yes | - | APS install key, used for initial registration to obtain a Token |
| `ENDPOINT_ADDR` | Yes | `https://cn-shanghai.agent-security.aliyuncs.com` | Agent security service address, covering LLM and Tool Call security auditing, identity authentication, and management |

## Security Policies

### LLM

| Detection Stage | Action | Description |
|-----------------|--------|-------------|
| Request | `allow` | Request is allowed through normally |
| Request | `block` | Request is intercepted, a security notice is returned; risky requests will not be sent to the model |
| Request | `hint` | Request is flagged, a hint is returned without blocking |
| Response | `allow` | Response is allowed through normally |
| Response | `block` | Response is intercepted, a security notice is returned |
| Response | `hint` | Response is flagged, a hint is returned without blocking |

### Tool Call

| Detection Stage | Action | Description |
|-----------------|--------|-------------|
| Pre-execution | `allow` | Tool call request is allowed through, executed normally |
| Pre-execution | `block` | Tool call request is intercepted, a security notice is returned |
| Post-execution | `allow` | Tool call result passes detection, returned normally |
| Post-execution | `block` | Tool call result is intercepted, a security notice is returned |
