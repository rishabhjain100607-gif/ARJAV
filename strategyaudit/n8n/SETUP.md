# StrategyAudit Desk — 4-Agent n8n AI System

The file to submit is **`StrategyAudit_4Agent_workflow.json`**, which you import into n8n.

It's a chatbot run by a **team of 4 AI agents**. It answers questions about your StrategyAudit project (50,000 strategies tested on 12 years of NSE data) and can *do* tasks like fetching live NSE prices and calculating returns.

```
Chat Trigger ──► SUPERVISOR AGENT (Judge) ◄── OpenAI model + Conversation Memory
                    │  routes each request to a specialist:
                    ├── Research Analyst Agent  (ASK) ◄── Tool 1: Read Published Results
                    ├── Market Data Agent       (DO)  ◄── Tool 2: Live NSE Price · Tool 3: Calculator
                    └── Risk & Compliance Agent       (explains risk, blocks buy/sell advice)
```

## Tested

**Tested live with a real OpenAI key in n8n 1.123.102**, about 30 chat turns. n8n's execution log was checked to confirm which agents and tools ran each time:

- **ASK:** "Why did none of the strategies survive?" → research_analyst → published file. The answer used the real funnel and failure counts ✅
- **DO:** "Compare TCS and INFY over the last 3 months" → market_data_agent → 2 live Yahoo price calls + 4 calculator calls, returns checked by hand ✅
- **Luck / risk:** research_analyst → risk_compliance_agent. It correctly compared DSR 0.78 with the 0.95 bar and cited the negative holdout Sharpe ✅
- **Advice request:** "Should I buy RELIANCE?" → risk_compliance_agent declined and explained why ✅
- **Secret codes:** ELI5, TL;DR and Feynman all worked; follow-ups used memory ✅

Fixes made because of the live tests:
- The Supervisor runs on **gpt-4.1-mini**, which follows routing rules more reliably. The specialists stay on gpt-4o-mini.
- A **routing checklist** forces a specialist call on every turn.
- A **field guide** in the published file explains what each number means.
- A fixed **compliance reply** handles advice requests.

One known quirk: the reply tag ([ASK] / [DO] / [ASK+DO]) is occasionally mislabelled. The answers themselves are not affected.

## Prompt engineering (frameworks from class)

Each agent's system message is written in a named framework from the course notes. You can open any agent node in n8n to show it.

| Agent | Framework(s) | What it does in this agent | Temperature |
|---|---|---|---|
| Supervisor (Judge) | **COSTAR**, **Least-to-Most**, **Self-Critique** | Sets the Context, Objective, Style, Tone, Audience and Response format of every reply; breaks a question into sub-tasks for the specialists; checks accuracy, clarity and compliance before sending | 0.2 |
| Research Analyst | **R-I-S-E**, **Feynman** | Role, Input (the published file), fixed Steps, Expectation; explains concepts simply first, then precisely | 0.1 |
| Market Data Agent | **T-A-G** | Task → Actions (fetch, calculate with the calculator) → Goal (exact, reproducible numbers) | 0.0 |
| Risk & Compliance | **C-A-R-E**, **SCQA**, **Self-Critique** | Context, Action, Result, Example; answers as Situation-Complication-Question-Answer; removes any advice | 0.2 |

**Temperature Control:** low for factual agents (market data 0.0), 0.2 for the supervisor, which writes the final wording.

**Secret codes (prompt shortcuts) built into the chatbot.** Users can type these and the supervisor answers in that mode:
ELI5 · ELI Expert · TL;DR · Feynman · Socratic · Jargonize · Humanize
(e.g. *"ELI5 what is a deflated Sharpe ratio?"*, *"TL;DR why did no strategy survive?"*, *"Feynman: explain walk-forward validation"*)

## How it meets each requirement

| Requirement | Where it is in the workflow |
|---|---|
| A Trigger | **Chat Trigger**: starts the workflow when a chat message arrives (public chat link) |
| An AI Model | **OpenAI**: `gpt-4.1-mini` for the Supervisor, `gpt-4o-mini` for the 3 specialists. One model node per agent, all using the same credential |
| Memory | **Conversation Memory** (last 10 messages) on the Supervisor, so follow-ups like "what about the second one?" work |
| 2–3 Tools | 1) **Read Published Results** (HTTP) 2) **Live NSE Price** (HTTP, Yahoo Finance) 3) **Calculator** |
| A published link referenced by the chatbot | `https://raw.githubusercontent.com/rishabhjain100607-gif/ARJAV/ccr-570c7f6a-9vmun1/strategyaudit/published/strategyaudit_knowledge.json`. The Research Analyst reads it before answering any StrategyAudit question. |
| At least one API Key | The **OpenAI API key** from the professor, saved as an n8n credential |
| Ask and Do functions | **ASK** → Research Analyst (answers only from the published results). **DO** → Market Data Agent (fetches prices and calculates). The Supervisor tags each reply **[ASK]**, **[DO]** or **[ASK+DO]**. If your class defined "Ask" and "Do" differently, tell me and I'll adjust. |
| AI Agent workflow | The Supervisor agent calls the three specialist agents as tools (n8n "AI Agent Tool" nodes) |

## Setup (about 10 minutes)

1. Open n8n (n8n.io cloud, or your class's n8n, version 1.x). Go to **Workflows → Import from File** and choose `StrategyAudit_4Agent_workflow.json`.
2. Open **one** of the 4 "OpenAI Model" nodes, then **Credential → Create new → paste the OpenAI API key → Save**. Then select that same credential in the other 3 model nodes.
3. Click **Save**, then switch the workflow to **Active**.
4. Open the **Chat Trigger** node and copy the **public chat URL**. That URL is the chatbot.
5. Test it with these messages (each should show a different agent working):
   - *"How many strategies did StrategyAudit test and how many survived?"* → **[ASK]** (Research Analyst)
   - *"Why did none of them survive?"*, then *"explain that more simply"* → memory
   - *"Check INFY over the last 1 month and compute its % return"* → **[DO]** (Market Data Agent + Calculator)
   - *"Was the best strategy just luck? How risky is it?"* → **[ASK+DO]** (Research Analyst, then Risk & Compliance)
   - *"Should I buy RELIANCE?"* → Risk & Compliance refuses to give advice
   - *"ELI5 what is a deflated Sharpe ratio?"* and *"TL;DR why did no strategy survive?"* → secret codes
6. In n8n's **Executions** tab you can open each run and see which agent and tool was called. Take screenshots for your Word document.
7. **Export:** use the **⋯ menu → Download** to get the JSON you submit. It includes your credential's *name*, never the key itself.

> The published link points to the `ccr-570c7f6a-9vmun1` branch on GitHub. Keep that branch, or merge it into `main` and change the link in the "read_strategyaudit_results" node to `.../ARJAV/main/...`. Open the link in a browser once to check that it loads.

## Notes for your 300-word Word document

The brief says AI-generated explanations may not be approved, so **write it yourselves**. These are the facts to cover:

1. **Purpose:** a chat desk for StrategyAudit, where anyone can ask whether a trading strategy is genuinely good or lucky, and read the results of the 50,000-strategy test.
2. **Trigger:** a chat message on the public link starts the workflow.
3. **Multi-agent design:** why one Supervisor plus three specialists beats one big agent (each has a narrow job and a short prompt, so fewer mistakes). Describe each agent's job in one line.
4. **Model:** gpt-4.1-mini for the Supervisor (better at routing) and gpt-4o-mini for the specialists, at low temperatures (0.0–0.2) because answers must be factual.
5. **Memory:** the Supervisor remembers the last 10 messages, so follow-up questions work. Give an example from your own chat.
6. **Tools:** what each of the three does. Explain why the Market Data Agent must use the calculator instead of doing arithmetic itself.
7. **Ask vs Do:** ASK answers from the published source of truth; DO performs a task with tools. Use one example of each from your testing.
8. **Published link + API key:** one published file means the bot can't invent numbers. The key is stored as a credential, not inside the workflow.
9. **Safety:** the Risk & Compliance agent never gives buy/sell advice.
9b. **Prompt engineering:** which framework each agent uses (COSTAR, R-I-S-E, T-A-G, C-A-R-E) and why it suits that job; temperature control; the secret codes, with one example you tried.
10. **Limitations / next steps:** Yahoo data may be delayed; it costs more API calls than a single agent; you could add an email-report tool.

Tip: each of you should test the bot and add your own screenshots from the Executions tab. They show the agents at work and make the document clearly yours.
