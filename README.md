# WhisperNet Command Center: Operations & Feature Guide

This guide details the functional capabilities of the WhisperNet intelligence platform, explaining how operators interact with the system and what each core feature provides during an active investigation.

---

## 1. Navigation Tabs Overview

The interface is divided into three distinct operational views:

*   **COMMAND CENTER (Tab 1):** The primary tactical dashboard. Used for real-time data ingestion, instant algorithmic classification, and immediate visual mapping of suspect networks.
*   **TIMELINE PATTERNS (Tab 2):** Historical tracking utility. Allows operators to investigate the exact chronological frequency of risk events tied to specific suspect aliases, helping to identify "operational hours" or structured behavioral routines.
*   **GLOBAL RISK VIEW (Tab 3):** Geospatial macro-analysis map. Translates suspected threat operations onto a worldwide grid to locate geographic logistics hubs and localize heavy regional threat densities.

---

## 2. Core Operational Features

### Payload Scanner & Ingest Engine
*   **What it does:** Serves as the primary entry point for raw intelligence data. Operators can drag-and-drop massive `.txt` chat logs spanning thousands of lines, or manually paste individual intercepted messages. 
*   **Target Lock Escalation:** A specialized toggle switch that forces the classification engine to apply stricter contextual scrutiny. When active, ambiguous phrasing is weighed far more heavily, escalating suspicion levels for intercepts sourced from known high-risk targets.

### Classification & Threat Verdict
*   **What it does:** Instantly translates complex natural language algorithm calculations into a clear, actionable verdict (`CLEAN`, `ELEVATED SUSPICION`, or `CRITICAL RISK`).
*   **Visual Risk Gauge:** Outputs an immediate percentage-based Confidence Score (0-100%), allowing operators to rapidly triage whether a communication warrants deeper human review.

### Live Network Topology (The Graph)
*   **What it does:** Automatically builds a dynamic, interactive web of interpersonal relationships between communication aliases.
*   **Structural Threat Mapping:** Suspects (Nodes) are visually colored and resized based on mathematical centrality. The graph automatically isolates hierarchy, visually differentiating Central Supply Hubs (Red/Large) from middle-men (Yellow) or isolated peripheral buyers (Blue).

### Priority Threat Feed
*   **What it does:** Acts as a continuous, live-scrolling radar. Every transmission the system successfully flags as "Suspicious" drops into this column, ignoring regular/safe communication.
*   **Financial Intelligence Extraction:** The feed actively runs parallel pattern recognition against the intercepts. If Ethereum (`0x...`) or Bitcoin hashes are detected inside the message, the feed explicitly attaches a "Financial Intel" badge and isolates the wallet string for immediate asset tracking.

### The Entity Dossier
*   **What it does:** Clicking on any suspect across the dashboard summons their comprehensive tracking profile. It aggregates their direct communication logs, associated cryptocurrency hashes, cloud keywords, and assumed network role into a single view.
*   **Executive PDF Reporting:** Features a built-in compilation engine that strips the dashboard layers and extracts a clean, standardized 1-page intelligence brief. It captures a live snapshot of the mapping graph alongside an AI-generated summary and the suspect's top 5 highest-risk logs for immediate printing or sharing.

### Forensic Stylometry (Author Fingerprinting)
*   **What it does:** A specialized comparison module located inside the Entity Dossier designed to combat alias swapping and burner accounts within the network.
*   **Identity Matching:** Operators can select two completely disconnected network aliases and run an "Identity Match". The engine compares their deep linguistic fingerprints (average sentence lengths, punctuation density, and highly specific slang usage overlap) to generate a percentage-based probability that both aliases are actually secretly operated by the exact same physical suspect.
