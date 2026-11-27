# StrategyAudit Analyst — n8n AI Agent workflow

The file to submit is **`StrategyAudit_Analyst_workflow.json`**, which you import into n8n.

It's a chatbot that answers questions about your StrategyAudit project (50,000 strategies tested on NSE data) and can also *do* small tasks: fetch live NSE prices and calculate returns.

## How it meets each requirement

| Requirement | Where it is in the workflow |
|---|---|
| A Trigger | **Chat Trigger**: starts the workflow when someone sends a chat message (public chat link) |
| An AI Model | **OpenAI Chat Model** (`gpt-4o-mini`) connected to the **AI Agent** node |
| Memory | **Conversation Memory** (Window Buffer Memory, last 10 messages), so it understands follow-up questions |
| 2–3 Tools | 1) **Read Published Results** (HTTP tool), 2) **Live NSE Price** (HTTP tool, Yahoo Finance), 3) **Calculator** |
| A published link referenced by the chatbot | `https://raw.githubusercontent.com/rishabhjain100607-gif/ARJAV/ccr-570c7f6a-9vmun1/strategyaudit/published/strategyaudit_knowledge.json`. The agent reads this before answering any StrategyAudit question. |
| At least one API key | The **OpenAI API key** from the professor, saved as an n8n credential |
| Ask and Do functions | **ASK:** questions about the audit are answered only from the published file. **DO:** tasks like "check TCS over 1 month" call the price tool and the calculator. Both modes are written into the agent's system message. If your class defined "Ask" and "Do" differently (e.g. specific nodes), tell me and I'll adjust. |

## Setup (about 10 minutes)

1. Open n8n (n8n.io cloud, or your class's n8n). Go to **Workflows → Import from File** and choose `StrategyAudit_Analyst_workflow.json`.
2. Double-click **OpenAI Chat Model**, then **Credential → Create new → paste the OpenAI API key → Save**.
3. Click **Save**, then switch the workflow to **Active**.
4. Open the **Chat Trigger** node and copy the **public chat URL**. That URL is the chatbot.
5. Test it with these messages:
   - *"How many strategies did StrategyAudit test and how many survived?"* (ASK)
   - *"Why did none survive?"* then *"Explain that like I'm new to finance"* (memory)
   - *"Check INFY over the last 1 month and compute its % return"* (DO: price tool + calculator)
   - *"Should I buy RELIANCE?"* It should refuse to give investment advice.
6. **Export:** use the **⋯ menu → Download** to get the JSON you submit. It will include your credential's *name*, but never the key itself.

> The published link points to the `ccr-570c7f6a-9vmun1` branch on GitHub. Keep that branch, or merge it into `main` and change the link to `.../ARJAV/main/...`. Open the link in a browser once to check that it loads.

## Notes for your 300-word Word document

The brief says AI-generated explanations may not be approved, so **write it yourselves**. These are the facts to cover, in a suggested order:

1. **Purpose:** a chatbot front-end for StrategyAudit. Anyone can ask whether a trading strategy is genuinely good or lucky, and read the results of the 50,000-strategy test.
2. **Trigger:** what starts it (a chat message on the public link) and why a chat trigger suits a chatbot.
3. **AI Agent + model:** the agent is the "brain" that decides which tool to call. The OpenAI model (gpt-4o-mini, temperature 0.2 for factual answers) generates the replies. Mention the system message and the rules it sets (no invented numbers, no investment advice).
4. **Memory:** it keeps the last 10 messages, so a follow-up like "explain the second one" works. Give an example from your own testing.
5. **Tools (one or two lines each):** the published-results reader, the live price fetcher, and the calculator. Say why an LLM should use a calculator instead of doing arithmetic itself.
6. **Ask vs Do:** ASK answers from the published source of truth; DO performs a task with tools. Use one example of each from your own chats.
7. **Published link + API key:** why the bot reads a published file (one source of truth, no hallucinated numbers) and how the API key is stored as a credential, not inside the workflow.
8. **Limitations / what you'd add next:** for example, Yahoo data can be delayed, it isn't investment advice, and it could gain an email or Google Sheets tool.

Tip: each of you should test the bot and add your own screenshots. It makes the document clearly yours.
