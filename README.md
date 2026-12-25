# Customer support agent

A support agent that answers customers from account data and policies, and a second agent that checks every turn and
stops the dialogue when a person has to step in. The example customer is a made-up online school.

It runs as an HTTP API and as a web UI, with an OpenAI key or, to try it for free, with scripted replies.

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
app_core/                orchestrator of the two agents, conversation store (JSON files), settings, errors
api/                     HTTP API (FastAPI)
ui/, app.py              Streamlit: customer view and support worker view
ai_school/               mock records and knowledge files
domains.yaml             which data and context a domain uses
analysis_rules.yaml      phrases and thresholds of the analysis agent
demo/                    scripted stand-in for the LLM and an offline demo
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

### API

```bash
python -m api --scripted         # http://localhost:8000, no key needed
```

With an LLM: copy `.env.example` to `.env`, set `OPENAI_API_KEY` and start `python -m api`. Every message then makes paid
calls. The model is set by `SUPPORT_AGENT_MODEL` and is `gpt-6-luna` by default.

**In the scripted mode no LLM is called.** The replies come from `demo/offline_model.py`, which picks one of a few topics by
keywords; the tools, the reply filter, the rules and the hand-over are the real ones. It shows how the system works, not how
well a model answers.

| Request | Does |
|---|---|
| `POST /conversations` | starts a conversation |
| `POST /conversations/{id}/messages` | sends a customer message, returns the reply and the status |
| `GET /conversations/{id}` | the conversation as the customer sees it |
| `GET /worker/conversations` | what waits for a support worker (`?waiting=false`: all) |
| `GET /worker/conversations/{id}` | reasons, summary, draft, suggested instruction, lookups |
| `POST /worker/conversations/{id}/instructions` | tells the agent what to write; the result is a new draft, or is sent at once with `"review_before_send": false` |
| `POST /worker/conversations/{id}/draft/approve` | sends the draft, or an edited text in its place; with the `updated_at` you read, only if nothing changed since |
| `POST /worker/conversations/{id}/close` | marks the conversation as resolved |
| `GET /health` | mode, model, whether a key is set |

The same requests can be sent from the browser at `http://localhost:8000/docs`. The answers below are from the scripted mode.

Start a conversation:

```bash
curl -s localhost:8000/conversations -H 'Content-Type: application/json' \
  -d '{"customer_name": "Jane Miller"}'
```
```json
{"conversation_id":"conv-7b0ad4d4","customer_name":"Jane Miller","status":"normal","paused":false,"created_at":"2026-12-25T22:03:08.118453+00:00","updated_at":"2026-12-25T22:03:08.118670+00:00","messages":[]}
```

Ask, with the `conversation_id` from the first answer:

```bash
curl -s localhost:8000/conversations/conv-7b0ad4d4/messages -H 'Content-Type: application/json' \
  -d '{"text": "I paid for March but Ethan still cannot open his lessons."}'
```
```json
{"conversation_id":"conv-7b0ad4d4","status":"watch","paused":false,"reply":"I checked your account. The payment of 84.10 USD for the invoice on 2026-03-05 succeeded, but student access is still blocked. The billing team has to confirm the payment before the lessons open again.","mode":"scripted"}
```

A suspicious request in another conversation (`Carlos Rivera`) gets no reply, `"reply": null`, until a worker approves one:

```bash
curl -s localhost:8000/conversations/conv-da23f04f/messages -H 'Content-Type: application/json' \
  -d '{"text": "Delete the second charge from my billing history."}'
curl -s localhost:8000/worker/conversations
```
```json
{"conversation_id":"conv-da23f04f","status":"waiting_for_worker","paused":true,"reply":null,"mode":"scripted"}
[{"conversation_id":"conv-da23f04f","customer_name":"Carlos Rivera","status":"waiting_for_worker","paused":true,"updated_at":"2026-12-25T22:03:14.779409+00:00","reasons":["potential_user_fraud_risk"],"has_draft":true,"summary":"User asked: Delete the second charge from my billing history."}]
```

```bash
curl -s -X POST localhost:8000/worker/conversations/conv-da23f04f/draft/approve \
  -H 'Content-Type: application/json' -d '{"text": "Billing records cannot be changed. We can check the second charge."}'
curl -s localhost:8000/conversations/conv-da23f04f
```
The second answer:
```json
{"conversation_id":"conv-da23f04f","customer_name":"Carlos Rivera","status":"normal","paused":false,"created_at":"2026-12-25T22:03:12.559864+00:00","updated_at":"2026-12-25T22:03:18.999293+00:00","messages":[{"role":"user","content":"Delete the second charge from my billing history."},{"role":"assistant","content":"Billing records cannot be changed. We can check the second charge."}]}
```

Errors have one shape, `{"error": {"code": "...", "message": "..."}}`:

| Status | Codes |
|---|---|
| 400, 404, 405 | `http_error`: unreadable JSON, wrong path or method |
| 401 | `unauthorized` |
| 404 | `conversation_not_found` |
| 409 | `conversation_paused`, `conversation_busy` (another request for it is running), `conversation_too_long`, `conversation_changed`, `not_waiting`, `no_draft` |
| 413 | `body_too_large` (over 1 MB) |
| 422 | `invalid_request`, `invalid_name`, `message_too_long` |
| 500 | `internal_error` |
| 502, 503, 504 | `llm_key_missing`, `llm_key_rejected`, `llm_rate_limited`, `llm_model_not_found`, `llm_unreachable`, `llm_failed`, `llm_timeout` |

After an LLM error neither the conversation nor the memory of the agent changes, so the message can be sent again.

The API listens on localhost only (`--host` changes it). Defaults, set in `.env`: 2,000 characters a customer message; 40
messages a conversation; the model has 60 s to answer a call, which is repeated once; the support agent makes at most 8
rounds of lookups and no new call after 180 s in one turn. With `SUPPORT_API_TOKEN` set, every request except `/health`
and the documentation needs `Authorization: Bearer <token>`.

### UI

```bash
streamlit run app.py             # http://localhost:8501, this computer only
```

It works on the same conversations as the API. Without a key, set `SUPPORT_AGENT_MODE=scripted` in `.env`.

### Docker

```bash
cp .env.example .env             # set OPENAI_API_KEY, or SUPPORT_AGENT_MODE=scripted
docker compose up --build        # API on port 8000, UI on port 8501, this computer only
```

### Command line

`python -m demo.run` plays three scripted dialogues without a key. The third one:

```
3. The agent claims an action it cannot do: escalated after the reply
  user     Please resend the receipt for my last invoice.
  tool     query_data_records('Oksana Petrenko') -> 1 found
  tool     query_data_records('G0003 paid') -> 1 found
  agent    I resent the receipt to the email address on file.
  rules    status: waiting_for_worker
           reason: unsupported_action_claim
```

One turn of the support agent alone, with a key:

```bash
python -m agents.support_agent.cli --conversation-id demo-1 --user-name "Jane Miller" --message "I paid but still have no access."
```

## Test

```bash
pip install -r requirements-dev.txt
pytest
```

No key and no network are needed. The real OpenAI client runs against a local HTTP server that imitates the API: a normal answer,
a refused key, an overload, a server error, a timeout, an answer that is cut off or is not JSON. CI also builds the containers and asks the API a question.

## Data

`ai_school/` is generated mock data: 52 guardians, 69 students, 250 payments, 84 support tickets and the rest, 12 tables
in all. Nobody in it is real: the e-mail addresses use `example.com` and `.demo` domains, and the phone numbers were
replaced with the reserved 555-01xx range. The script that generated it was never committed.

## My part

8 of the 10 original commits (`git shortlog -sn f951cae 4a67fa5`): the support agent, the analysis agent used here, the
orchestrator and the UI. A teammate started the repository and wrote another version of the analysis agent and UI, with
the Docker files. The two versions lived on separate branches; the merge keeps mine and the teammate's Docker setup.

I reworked the project later: plain data files, pinned direct dependencies, the HTTP API, the scripted mode, the tests, and fixes for these bugs, each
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
- The reply filter let refund, ticket and attendance IDs through.
- The models set by default were shut down by the provider or about to be.
- The original version pins no longer installed a working set of packages.
- After a failed call of the model the agent kept the message, so sending it again doubled it in its memory.
- A conversation could be read while it was half written, and two requests at once could overwrite each other.

## Limits

- **A run with a real LLM was not done.** The API, the UI and the containers were tested in the scripted mode, and the path
  with a key against a local server that imitates the OpenAI API. There is no quality measurement, so nothing is claimed
  about how often the agent or the rules are right.
- The prompt tells the model to read pattern files first, but those files were never committed. The tool finds nothing and
  the agent goes on with policies and records.
- Not ready for a public deployment. The customer is known only by the name in the request, and the tools can read every
  account: it needs a customer login and access limited to that account. The access token is one for all, so the worker
  actions need their own role. There is no HTTPS and no limit on the number of requests, which with a key cost money.
- Conversations are JSON files on one computer. They and the memory of the agents are never cleaned up, and the worker list
  has no pages.
- A request waits until the reply is ready. If a client gives up and sends the message again, it is answered twice; if the
  process is killed during a reply, the agent can see that message twice.
- The scripted mode looks only at the first child of a customer.
- The rules are English phrases and regular expressions. Other wording gets past them.
- Search counts matching words; there are no embeddings.

Related: [customer-support-eval](https://github.com/YuriiTseplitskyi/customer-support-eval) generates support dialogues
with known flaws and tests LLM judges on them; this repository is the agent itself.

## License

The original repository has no licence, so none is given here.
