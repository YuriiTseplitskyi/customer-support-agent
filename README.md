# Customer support agent

A support agent that answers customers from account data and policies, and a second agent that checks every turn and
stops the dialogue when a person has to step in. The example customer is a made-up online school.

Team project (two people), March 2026.

```mermaid
flowchart LR
    U[Customer] --> S[Support agent<br/>LLM + 4 read-only tools]
    S <--> D[(Mock records<br/>and policies)]
    S -- reply, filtered --> U
    S -- draft, if fraud is suspected --> W
    S --> A[Analysis agent<br/>rules on the dialogue]
    A -- normal, watch, resolved --> U
    A -- reasons, summary,<br/>suggested instruction --> W[Support worker]
    W -- instruction --> S
    W -- approved reply --> U
```

![Support worker view: an escalated dialogue with its reason](docs/worker_view.png)

## How it works

**Support agent** (`agents/support_agent`), a LangGraph loop of model and tools:

| Tool | Reads |
|---|---|
| `query_data_records` | 12 CSV tables: accounts, billing, lessons, old tickets |
| `read_policy_files` | rules on refunds, access, billing, subscriptions, lessons, response times |
| `read_reference_files` | how-to guides and product notes |
| `read_pattern_files` | playbooks for common cases (not in this repository, see Limits) |

The model decides which tools to call and when it knows enough to answer. All tools only read; the agent cannot refund,
resend or change anything. Before a reply is sent, a filter replaces record IDs, e-mail addresses and phone numbers.

**Analysis agent** (`agents/analysis_agent`) runs after every customer message, not only at the end. Its decision is made
by rules, not by a model; phrases and thresholds are in `analysis_rules.yaml`. It hands the dialogue over when:

- the message looks like fraud, an account takeover or a request to change records;
- the customer says they are unhappy, or repeats the same complaint or question;
- the reply states facts without a lookup, gives policy advice without a policy file, or claims an action was done;
- the reply asks for a password or card data, mentions internal systems, blames the customer, is rude or too long;
- the agent keeps asking questions (5) or the dialogue goes on too long (12 messages) without evidence.

**Hand-over.** The dialogue is paused. The worker sees the reasons, a summary and a suggested instruction, tells the
support agent what to write, edits or approves the draft, or closes the dialogue. For suspected fraud nothing is sent
before the worker approves. For the other reasons the reply has already been sent, and the worker corrects it.

**After a dialogue is resolved** the worker can correct its labels: status, category, intent, summary. An LLM proposes
the category and intent (7 categories, 12 intents); the summary is built by rules.

## Structure

```
agents/support_agent/    graph, prompt, contracts, command line
agents/analysis_agent/   graph, rules, labelling prompt, command line
agents/shared/           tools, search over CSV and markdown, fraud patterns, reply filter
app_core/                orchestrator of the two agents, conversation store (JSON files)
ui/, app.py              Streamlit: customer view and support worker view
ai_school/               mock records and knowledge files
domains.yaml             which data and context a domain uses
analysis_rules.yaml      phrases and thresholds of the analysis agent
demo/                    offline demo and the scripted stand-in for the LLM
tests/                   offline tests
```

## Run

Python 3.12.

```bash
git clone https://github.com/YuriiTseplitskyi/customer-support-agent.git
cd customer-support-agent
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Demo without a key

```bash
python -m demo.run
```

Three dialogues go through the real orchestrator, tools, reply filter and rules. **No LLM is called**: the tool calls
and the wording of the replies are a script in `demo/run.py`, so the demo shows how the system works, not how well a
model answers. The third dialogue:

```
3. The agent claims an action it cannot do: escalated after the reply
  user     Please resend the receipt for my last invoice.
  tool     query_data_records('Oksana Petrenko') -> 1 found
  tool     query_data_records('G0003 paid') -> 1 found
  agent    I resent the receipt to the email address on file.
  rules    status: waiting_for_worker
           reason: unsupported_action_claim
```

To look at the same dialogues in the UI, still without a key (sending a message there needs one):

```bash
python -m demo.run --keep
streamlit run app.py
```

### With an OpenAI key

Copy `.env.example` to `.env` and set `OPENAI_API_KEY`. These commands make paid API calls.

```bash
streamlit run app.py             # http://localhost:8501
```

One turn of the support agent from the command line:

```bash
python -m agents.support_agent.cli --conversation-id demo-1 --user-name "Jane Miller" --message "I paid but still have no access."
```

`docker compose up --build` starts the same UI in a container.

## Test

```bash
pip install -r requirements-dev.txt
pytest
```

No key and no network are needed. One test runs the real OpenAI client against a local HTTP server that imitates the API.

## Data

`ai_school/` is generated mock data: 52 guardians, 69 students, 250 payments, 84 support tickets and the rest, 12 tables
in all. Nobody in it is real: the e-mail addresses use `example.com` and `.demo` domains, and the phone numbers were
replaced with the reserved 555-01xx range. The script that generated it was never committed.

## My part

8 of the 10 original commits (`git shortlog -sn f951cae 4a67fa5`): the support agent, the analysis agent used here, the
orchestrator and the UI. A teammate started the repository and wrote another version of the analysis agent and UI, with
the Docker files. The two versions lived on separate branches; the merge keeps mine and the teammate's Docker setup.

I reworked the project later: plain data files, pinned dependencies, the demo, the tests, and fixes for these bugs, each
with a test:

- "Please send me the receipt, thanks" closed the dialogue as resolved and skipped all checks, fraud included.
- The reply filter replaced dates such as `2026-04-03` with "the phone number on file" and removed line breaks.
- A lookup was forgotten when a later one in the same turn found nothing, so a correct answer was escalated.
- Policy advice was escalated even when the agent had read the policy.
- The draft for a suspected fraud case was deleted before the worker saw it.
- A reply the worker had just approved could be escalated again, and the agent did not remember it in the next turn.
- The pause during a hand-over was only a disabled input field; the orchestrator now enforces it.
- The summary was lost during a worker review; an escalation already handled still produced an empty worker package.
- Saved state held a type that LangGraph will refuse to load; `.env` files of parent folders were read.
- The original version pins no longer installed a working set of packages.

## Limits

- The path with a real LLM was not run for this rework (no paid calls), and there is no quality measurement. No numbers
  on how often the agent or the rules are right are claimed.
- The prompt tells the model to read pattern files first, but those files were never committed. The tool finds nothing and
  the agent goes on with policies and records.
- The customer is known only by the name typed in the UI, and the tools can read every account. A real deployment needs a
  login and access limited to that account.
- The rules are English phrases and regular expressions. Other wording gets past them.
- Search counts matching words; there are no embeddings.
- The Docker files were not built for this rework.

Related: [customer-support-eval](https://github.com/YuriiTseplitskyi/customer-support-eval) generates support dialogues
with known flaws and tests LLM judges on them; this repository is the agent itself.

## License

The original repository has no licence, so none is given here.
