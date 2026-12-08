# NeuroRoute demo guide

## Prepare a fresh clone

The demo uses bundled fixtures. A fresh clone has no populated SQLite database, generated document index, or saved browser benchmark run. Install the dependencies from the repository root. The recorded Windows validation used Python 3.14.4, Node.js 26.5.1, and npm 12.2.3.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
npm.cmd --prefix frontend ci
~~~

## Run the offline demo

Use two PowerShell terminals at the repository root. Free port 5000 by stopping any existing Flask process you started, or use the alternate port instructions below. Keep your existing database, snapshots, and backups intact.

~~~powershell
.\.venv\Scripts\python.exe scripts/demo_offline.py --serve
~~~

~~~powershell
npm.cmd --prefix frontend run dev
~~~

Open `http://localhost:5173` and check for the **Offline simulation** banner. Flask listens on `127.0.0.1:5000`. Each launch initializes a new temporary `demo.db`, so history and benchmark results start empty. For a clean rerun, stop and restart the offline server, then reload the browser. Keep the normal application database and any backups intact.

The demo builds TF-IDF vectors and an in-memory FAISS index from the provided document when retrieval runs. A fresh clone needs no database snapshot, saved index, backup, `.env`, or Gemini access for this mode. The demo uses scripted model responses and makes zero Gemini calls. If a local `.env` sets `BENCHMARK_API_TOKEN`, enter that token locally in the benchmark form.

To keep a provider-backed Flask server running on port 5000, start the demo script with `--serve --port 5001` and set `$env:NEUROROUTE_BACKEND_URL = 'http://127.0.0.1:5001'` in the Vite terminal before starting Vite. Open the URL Vite prints if its default port is occupied.

## Three-minute walkthrough

1. Ask “What is the capital of Japan?” Show Tokyo and the fast-tier invocation.
2. Ask “What is 15% of 2400?” Show calculator evidence and the result, 360.
3. Ask “Calculate compound interest on 100000 at 12% annually, compounded monthly for 6 months. Show the formula.” Show the interest of 6,152.02, final amount of 106,152.02, formula working, and verification status.
4. Create `orion.txt` with the text “Project Orion launches on 18 May. Ada Chen leads it.” Upload it and ask “According to the attached report, when does Project Orion launch and who leads it?” Open the trace to inspect the retrieved evidence.
5. Ask “Design a university document architecture and compare privacy, latency, and cost.” This recorded offline case exercises advanced routing. The longer healthcare architecture prompt in the README can also be used to inspect route selection. The offline provider supplies a scripted response.
6. Ask “Verify whether this syllogism is valid: all roses are plants, all trees are plants, so all trees are roses.” Show rejection of the initial conclusion, corrective escalation, and the selected replacement.
7. Ask “Design a provider recovery strategy and compare architectural trade-offs.” The fixture simulates an advanced-model timeout. Inspect the fallback and verification in the execution trace.
8. Ask “Summarize the attached report.” without an attachment. Inspect the missing-document failure. The terminal evidence records HTTP 502 for this request.

For a quick arithmetic backup, “Calculate the average of 10, 20 and 30.” returns 20. Refresh **Analytics** after the requests to see recorded workspace metrics. In **Benchmark**, choose a subset of 10 and select **Run benchmark**. The resulting table compares 20 executions. The browser run uses the offline server's temporary database and is available for that session.

If the browser is unavailable, run `.\.venv\Scripts\python.exe scripts/demo_offline.py` for the terminal API walkthrough. It includes the fixed-versus-adaptive syllogism comparison, simulated verifier timeout, and missing-document case. [Recorded outcomes](reports/final_validation/OFFLINE_DEMO_RESULTS.json) · [Screenshots](docs/screenshots/)

## Run with Gemini

Copy `.env.example` to `.env` only if needed. Set `SECRET_KEY` and a valid, authorized `GEMINI_API_KEY` locally. The configurable defaults are `GEMINI_FAST_MODEL=gemini-3.5-flash-lite` and `GEMINI_ADVANCED_MODEL=gemini-4-hydrogen`. Confirm that the key has access to both models in your Gemini project. The default database is `neuroroute.db` at the repository root (`DATABASE_URL=sqlite:///neuroroute.db`), and the default Flask port is 5000. The schema initializes on startup. Retrieval creates its FAISS index in memory from the documents supplied with the request.

For a clean live rehearsal, set `DATABASE_URL=sqlite:///neuroroute-rehearsal.db` before startup and choose an unused filename if a prior rehearsal already used it. The normal Flask entry point reads `DATABASE_URL`. The offline demo always selects its own temporary database, and its `--port` flag only selects the listening port.

Stop the offline Flask server if it is using the same port, then run:

~~~powershell
.\.venv\Scripts\python.exe -m backend.app
~~~

Run Vite with the same frontend command. If Flask uses a nondefault port, set `NEUROROUTE_BACKEND_URL` before starting Vite. Provider-backed requests can send the query and retrieved excerpts to Gemini. The browser benchmark is disabled for the default live provider. Historical traces include one completed Flash-Lite fallback and a separate guarded run that withheld the fallback after mandatory verification could not run. Live Hydrogen recovery remains unverified. [Recorded live observations](README.md#recorded-live-gemini-observations)

## Reproduce the full offline benchmark

~~~powershell
.\.venv\Scripts\python.exe scripts/run_benchmark.py --limit 0 --repeats 1 --seed 42 --output reports/offline_benchmark
~~~

The CLI loads [the frozen 180-query fixture](datasets/sample_queries.json) and uses an in-memory database, independent of both the application database and the temporary browser demo database. It writes `results.json`, `results.csv`, and `report.md` to `reports/offline_benchmark/`. That directory is local and regenerable. The [accepted submission evidence](reports/final_validation/offline_benchmark/report.md) is a separate recorded run. Local databases, backups, live traces, credentials, and generated outputs stay local. Keep the presentation database intact and use the isolated demo or rehearsal database when experimenting.
