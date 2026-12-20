# Agent Team 🤖

**ENGR-126 Project 22: Agentic AI that Plans, Codes, Tests and Fixes.**

You type a goal in one sentence, not step-by-step instructions. Four local AI agents (running in Ollama) work as a team to turn it into a tested Python function. Plain Python acts as the manager.

**Everything runs locally.** No API keys, no internet, and no packages to install beyond Ollama.

## The team

| Agent | Job |
|-------|-----|
| **Planner** | Writes the plan: function name, parameters, what it returns, and the steps |
| **Coder** | Writes the Python function from the plan |
| **Tester** | Writes test cases from the plan only. It **never sees the code** |
| **Fixer** | Repairs the code when tests fail, or argues that a test is wrong. The Tester then reviews that test and decides |
| **Manager (plain Python, not an AI)** | Checks code with `ast` before running it, runs the tests itself in a separate process with a time limit, counts rounds, and stops the team |

Because the Tester only sees the plan, it can't just write tests that match the Coder's mistakes.

## Safety checks

Before any agent-written code runs, the manager reads it with `ast` and rejects it if it:

- imports anything outside the allowed list: `math`, `re`, `datetime`, `string`, `statistics`, `fractions`, `decimal`, `itertools`, `functools`, `collections`, `bisect`, `heapq`, `cmath`, `typing`
- uses banned names such as `open`, `exec`, `eval`, `compile`, `input`, `__import__`, `globals`, `getattr` (so no files, no `eval`/`exec`)

Approved code runs in a separate sandbox process with a time limit (10 seconds by default), which stops endless loops.

## Requirements

- Python 3.8 or newer (tkinter included, as on the standard Windows installer)
- [Ollama](https://ollama.com) running at `http://localhost:11434`
- At least one chat model pulled in Ollama
- No `pip install` needed. See `requirements.txt`

## Setup

```
ollama pull gemma4:e4b
```

Optional, for comparing different models on different roles:

```
ollama pull qwen3:8b
```

Make sure Ollama is running before you start the program.

## Running

In PyCharm: right-click `agent_team.py` and choose **Run 'agent_team'**. Or from a terminal:

```
python agent_team.py
```

## Using it

1. Pick a model for each of the four agents in the menus at the top (they default to `gemma4:e4b` if you have it). Click **↻ Refresh models** if you pulled a new one.
2. Type a goal, or choose one from the example goals menu (email validator, parallel resistance, letter grade, palindrome, leap year, Roman numerals, second largest number, Fahrenheit to Celsius).
3. Click **▶ Start the team**. Watch the diagram, the plan, the code, and the tests (grey = not run yet, green = passed, red = failed). The **Conversation** tab shows the agents' messages. Click **■ Stop** to end a run early.
4. When a run finishes, use **Try it yourself** to run the finished function in the sandbox with your own inputs. Try to find an input the tests didn't cover.

If tests keep failing, the Fixer gets up to 4 rounds. If it still fails, the function is saved as `..._unfinished`.

## Settings

Near the top of `agent_team.py` there is a "SWITCHES" section:

| Setting | Default | Meaning |
|---------|---------|---------|
| `MAX_ROUNDS` | 4 | Fix rounds before the manager gives up |
| `TEST_TIMEOUT` | 10 | Seconds the agents' code may run |
| `NUM_TESTS` | 6 | Tests the Tester writes |
| `MIN_DIFFERENT_INPUTS` | 4 | Fewer different test inputs and the Tester is sent back |
| `TESTER_RETRIES` | 3 | How many times the Tester may be sent back |
| `TEMPERATURE` | 0.2 | Model temperature |
| `LLM_TIMEOUT` | 600 | Seconds to wait for one model answer (big models load slowly) |
| `DEFAULT_MODEL` | `gemma4:e4b` | Preselected model |
| `EXAMPLE_GOALS` | (list) | Add your own one-sentence goals |
| `ALLOWED_IMPORTS` | (list) | Modules the agents' code may import |

## Output

Each run saves to an `agent_results/` folder next to the script:

```
agent_results/
  <function_name>.py                 finished, tested function (header has goal, models, plan, result)
  <function_name>_unfinished.py      saved if tests still failed after the fix rounds
  <function_name>_conversation.txt   full transcript of the team's messages
  findings.csv                       one row per run, for comparing models
```

A saved `.py` file contains the team's tests at the bottom, so you can run it directly to re-check them.

`findings.csv` records date, goal, the model used for each agent, outcome, number of tests, fix rounds, messages, how often the Tester was sent back, how often the Fixer argued a test was wrong, how that was settled, time in seconds, and the output file. It's handy for a findings table when you compare models.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| Model menus are empty | Start Ollama, pull a model, then click **↻ Refresh models** |
| Very slow first answer | Large models load slowly the first time; the timeout is 600 s. Try a smaller model |
| Run ends as `_unfinished` | Tests still failed after 4 rounds. Try a clearer goal or a stronger Coder/Fixer model |
| "Import not allowed" style errors | The agent used a module outside `ALLOWED_IMPORTS`; add it to the list only if it's safe |
