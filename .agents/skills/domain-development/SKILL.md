---
name: gw-core-domain-development
description: Develop and qualify GW-Core interfaces and domain functionality.
---

# Domain development

Scientific data contracts, units, conventions and reproducible metadata.

Read SPECIFICATIONS.md and ARCHITECTURE.md. Identify the interface and fixture affected by the task, implement the smallest complete change, test valid inputs and invalid boundaries, then document numerical or resource evidence when relevant. Run the repository checks in AGENTS.md.

## Domain workflow

Own detector-neutral data and metadata contracts. The detector repositories own response and instrument-specific conventions; native repositories own accelerated implementations.

Use the implementation checkpoint in TODO.md and its acceptance evidence in DEV_PLAN.md. Establish a minimal independent fixture, then implement the selected capability. For computational changes, measure precision, memory and runtime on representative inputs. Keep documentation and test status synchronized.
