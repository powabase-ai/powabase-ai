# Changelog

## [0.25.0](https://github.com/powabase-ai/powabase-ai/compare/v0.24.0...v0.25.0) (2026-12-29)


### ⚠ BREAKING CHANGES

* saved URLs that resolve to internal or non-public addresses (or do not resolve) are refused or skipped unless AGENTIC_OUTBOUND_ALLOW admits them; workflow code blocks stop running unless AGENTIC_CODE_BLOCKS_ENABLED=true is set on the API and the worker; PADDLEOCR_BASE_URL / LIGHTON_BASE_URL / LLAMAPARSE_BASE_URL provider rows are ignored. See "Upgrade notes" in the README.

### Features

* check URLs a project, an end user or a model chooses before the service requests them; code blocks off by default ([#169](https://github.com/powabase-ai/powabase-ai/issues/169)) ([dad46b6](https://github.com/powabase-ai/powabase-ai/commit/dad46b6336cb71d8088bafd90ebadebca0b5d64c))

## [0.24.0](https://github.com/powabase-ai/powabase-ai/compare/v0.23.3...v0.24.0) (2026-12-22)


### Features

* **runs:** per-run provider keys for agent and orchestration runs ([#167](https://github.com/powabase-ai/powabase-ai/issues/167)) ([d27cd22](https://github.com/powabase-ai/powabase-ai/commit/d27cd22c138bd6c7552741f531f1c61e9dcbe045))

## [0.23.3](https://github.com/powabase-ai/powabase-ai/compare/v0.23.2...v0.23.3) (2026-12-17)


### Bug Fixes

* carry a session's citation units into the runs that continue it ([#164](https://github.com/powabase-ai/powabase-ai/issues/164)) ([74d78de](https://github.com/powabase-ai/powabase-ai/commit/74d78dea9a4977e26008cc21c7adf68f04e403a8))

## [0.23.2](https://github.com/powabase-ai/powabase-ai/compare/v0.23.1...v0.23.2) (2026-12-16)


### Bug Fixes

* an agent's knowledge search enriches the query at the knowledge base's reasoning effort ([#162](https://github.com/powabase-ai/powabase-ai/issues/162)) ([7918260](https://github.com/powabase-ai/powabase-ai/commit/7918260f18b4e2883eab5fc4bcc40e2edb651668))
* settings default to gpt-5.4-mini and no picker offers a model OpenAI shut down in Oct/Dec 2026 ([#163](https://github.com/powabase-ai/powabase-ai/issues/163)) ([9859bbd](https://github.com/powabase-ai/powabase-ai/commit/9859bbdd86fdb6a96909de3bc26b8bd1ab64fe11))

## [0.23.1](https://github.com/powabase-ai/powabase-ai/compare/v0.23.0...v0.23.1) (2026-12-16)


### Bug Fixes

* retry a refused storage download and re-queue indexing instead of dropping page ranges ([#160](https://github.com/powabase-ai/powabase-ai/issues/160)) ([6c98b6d](https://github.com/powabase-ai/powabase-ai/commit/6c98b6d188e9e080bc4a3fb3dd21adf5ff7ccf06))

## [0.23.0](https://github.com/powabase-ai/powabase-ai/compare/v0.22.0...v0.23.0) (2026-12-14)


### Features

* orchestration stream events name the agent that produced them ([#156](https://github.com/powabase-ai/powabase-ai/issues/156)) ([b242a63](https://github.com/powabase-ai/powabase-ai/commit/b242a63dfb2571b142eddd9a1e3329413850fe63))
* orchestration sub-agents keep their own model and run settings ([#157](https://github.com/powabase-ai/powabase-ai/issues/157)) ([b06eb72](https://github.com/powabase-ai/powabase-ai/commit/b06eb72ab57494c2a58783be77a9a337f66ac9d0))


### Bug Fixes

* an orchestration applies a sub-agent's own tool rules and hooks ([#158](https://github.com/powabase-ai/powabase-ai/issues/158)) ([bd6fbc0](https://github.com/powabase-ai/powabase-ai/commit/bd6fbc03fb2b4b786520016b48bc1b67b39e7de9))

## [0.22.0](https://github.com/powabase-ai/powabase-ai/compare/v0.21.0...v0.22.0) (2026-12-13)


### Features

* citations in orchestration runs ([#153](https://github.com/powabase-ai/powabase-ai/issues/153)) ([8df709e](https://github.com/powabase-ai/powabase-ai/commit/8df709ebe2cd9c10cd7c929fbc69fc9959b8898b))
* get and delete one orchestration session ([#151](https://github.com/powabase-ai/powabase-ai/issues/151)) ([7b765eb](https://github.com/powabase-ai/powabase-ai/commit/7b765eb2f8da8828d29e1c7c6700ccb78025165e))
* one knowledge base can serve several orchestration agents with different source filters ([#154](https://github.com/powabase-ai/powabase-ai/issues/154)) ([c2c6840](https://github.com/powabase-ai/powabase-ai/commit/c2c6840dc8bb9aff338f24cf615ad0473638c692))
* tool entities give an orchestration's supervisor its own tools ([#152](https://github.com/powabase-ai/powabase-ai/issues/152)) ([f487972](https://github.com/powabase-ai/powabase-ai/commit/f487972822ffe0c85d3b6be3c83dbc60cb864a0b))


### Bug Fixes

* an orchestration's answer is its supervisor's final answer ([#150](https://github.com/powabase-ai/powabase-ai/issues/150)) ([68e6cf5](https://github.com/powabase-ai/powabase-ai/commit/68e6cf554e47e19c00312f18bcbdc4d17c26ff31))

## [0.21.0](https://github.com/powabase-ai/powabase-ai/compare/v0.20.0...v0.21.0) (2026-12-08)


### Features

* auto context mode, which sends a page image only when the page needs it ([#146](https://github.com/powabase-ai/powabase-ai/issues/146)) ([9580f6b](https://github.com/powabase-ai/powabase-ai/commit/9580f6b250e1aff4a685e88de146d8e98bd8a5d5))


### Bug Fixes

* **deps:** bump powabase-agentic to 0.11.1 ([#148](https://github.com/powabase-ai/powabase-ai/issues/148)) ([332cff1](https://github.com/powabase-ai/powabase-ai/commit/332cff1d4b858db7743f23554efec18c6bc35dd1))

## [0.20.0](https://github.com/powabase-ai/powabase-ai/compare/v0.19.0...v0.20.0) (2026-12-08)


### Features

* cite knowledge-base documents by pdf page ([#144](https://github.com/powabase-ai/powabase-ai/issues/144)) ([4f76bc5](https://github.com/powabase-ai/powabase-ai/commit/4f76bc5c2c350abea6bc654023589f55e327445b))

## [0.19.0](https://github.com/powabase-ai/powabase-ai/compare/v0.18.0...v0.19.0) (2026-12-07)


### Features

* add Lyceum as an LLM provider ([#142](https://github.com/powabase-ai/powabase-ai/issues/142)) ([d3ea42d](https://github.com/powabase-ai/powabase-ai/commit/d3ea42d3f794d4b214443878adbc286a0e34e21a))

## [0.18.0](https://github.com/powabase-ai/powabase-ai/compare/v0.17.1...v0.18.0) (2026-12-06)


### Features

* let a run choose text or image delivery for a runtime knowledge base ([#139](https://github.com/powabase-ai/powabase-ai/issues/139)) ([d544043](https://github.com/powabase-ai/powabase-ai/commit/d54404319ac42563f4e9120ee29095774ade00d5))


### Bug Fixes

* **deps:** bump powabase-agentic to 0.9.0 ([#140](https://github.com/powabase-ai/powabase-ai/issues/140)) ([5b52548](https://github.com/powabase-ai/powabase-ai/commit/5b52548b8bb2928950e48d28bef7278dbef283fb))

## [0.17.1](https://github.com/powabase-ai/powabase-ai/compare/v0.17.0...v0.17.1) (2026-12-05)


### Bug Fixes

* **deps:** bump powabase-agentic to 0.8.1 ([#137](https://github.com/powabase-ai/powabase-ai/issues/137)) ([0e246ed](https://github.com/powabase-ai/powabase-ai/commit/0e246ed85927cb0e00b0b34037d412c6a9613dcf))
* include over-budget search hits as text instead of dropping them ([#135](https://github.com/powabase-ai/powabase-ai/issues/135)) ([ae3afb0](https://github.com/powabase-ai/powabase-ai/commit/ae3afb01cdb5178bbb800d1bf68435118d1ea306))
* keep silent model streams alive with SSE keepalives ([#134](https://github.com/powabase-ai/powabase-ai/issues/134)) ([b6c4d60](https://github.com/powabase-ai/powabase-ai/commit/b6c4d601493dec961d0c75cbe14410e50d47b400))


### Documentation

* describe the Berget key check on its own terms ([#136](https://github.com/powabase-ai/powabase-ai/issues/136)) ([f875bd6](https://github.com/powabase-ai/powabase-ai/commit/f875bd671eae6396d5e21f688520d142be38b832))

## [0.17.0](https://github.com/powabase-ai/powabase-ai/compare/v0.16.1...v0.17.0) (2026-12-04)


### Features

* add Berget AI provider keys and model support ([#131](https://github.com/powabase-ai/powabase-ai/issues/131)) ([ae8423b](https://github.com/powabase-ai/powabase-ai/commit/ae8423bce607f1cca9735fb0f1eb29dee07dedad))

## [0.16.1](https://github.com/powabase-ai/powabase-ai/compare/v0.16.0...v0.16.1) (2026-12-04)


### Bug Fixes

* **indexing:** retry a lock conflict lost before the claim instead of stranding the row ([#128](https://github.com/powabase-ai/powabase-ai/issues/128)) ([bb7ef6f](https://github.com/powabase-ai/powabase-ai/commit/bb7ef6f8b66abaffd6de3d4e9389886d3e94be0c))
* platform keys only go to operator-configured endpoints ([#132](https://github.com/powabase-ai/powabase-ai/issues/132)) ([3218955](https://github.com/powabase-ai/powabase-ai/commit/32189553290705fa4dbef9b53c2a563d55c1aa2b))

## [0.16.0](https://github.com/powabase-ai/powabase-ai/compare/v0.15.0...v0.16.0) (2026-11-27)


### ⚠ BREAKING CHANGES

* relicense under PolyForm Noncommercial 1.0.0 ([#125](https://github.com/powabase-ai/powabase-ai/issues/125))

### Features

* relicense under PolyForm Noncommercial 1.0.0 ([#125](https://github.com/powabase-ai/powabase-ai/issues/125)) ([212e7c1](https://github.com/powabase-ai/powabase-ai/commit/212e7c17cb5a596ec372e0d76108cff5ccab167b))

## [0.15.0](https://github.com/powabase-ai/powabase-ai/compare/v0.14.2...v0.15.0) (2026-11-24)


### Features

* multi-replica project-api — cross-process approvals, run admission control, session metadata, stale-run cleanup ([#123](https://github.com/powabase-ai/powabase-ai/issues/123)) ([e108280](https://github.com/powabase-ai/powabase-ai/commit/e108280577fa8a362403f682db1ba2472002ef21))

## [0.14.2](https://github.com/powabase-ai/powabase-ai/compare/v0.14.1...v0.14.2) (2026-11-10)


### Bug Fixes

* **deps:** bump powabase-agentic from 0.6.1 to 0.6.2 ([#121](https://github.com/powabase-ai/powabase-ai/issues/121)) ([b3e6c69](https://github.com/powabase-ai/powabase-ai/commit/b3e6c69e920739593e3dbe4f897e47af28c7cd8f))

## [0.14.1](https://github.com/powabase-ai/powabase-ai/compare/v0.14.0...v0.14.1) (2026-10-16)


### Bug Fixes

* download page texts concurrently ([#113](https://github.com/powabase-ai/powabase-ai/issues/113)) ([01ece00](https://github.com/powabase-ai/powabase-ai/commit/01ece00a5dcf1e7d73c5c53a528e947cd67bb00c))

## [0.14.0](https://github.com/powabase-ai/powabase-ai/compare/v0.13.2...v0.14.0) (2026-10-08)


### Features

* run-wide citation keys for ReAct runs, with opt-in MCP result keying ([#108](https://github.com/powabase-ai/powabase-ai/issues/108)) ([7f47ba0](https://github.com/powabase-ai/powabase-ai/commit/7f47ba05286b55cfc2675a15fdfe06694e755399))

## [0.13.2](https://github.com/powabase-ai/powabase-ai/compare/v0.13.1...v0.13.2) (2026-10-06)


### Bug Fixes

* **deps:** bump powabase-agentic from 0.6.0 to 0.6.1 ([#110](https://github.com/powabase-ai/powabase-ai/issues/110)) ([cfa8047](https://github.com/powabase-ai/powabase-ai/commit/cfa8047f54b854d25f17b7524d80de3c519edde0))

## [0.13.1](https://github.com/powabase-ai/powabase-ai/compare/v0.13.0...v0.13.1) (2026-10-02)


### Bug Fixes

* keep graph_index lookups to the KB's partition, and bound pooled connections ([#105](https://github.com/powabase-ai/powabase-ai/issues/105)) ([b63d150](https://github.com/powabase-ai/powabase-ai/commit/b63d150b636c335764a78b73721c2a4d6b6e7a6e))

## [0.13.0](https://github.com/powabase-ai/powabase-ai/compare/v0.12.0...v0.13.0) (2026-10-02)


### Features

* offer Claude 5.5, Fable 5.1, GPT-6, Gemini 3.8 Flash and Kimi K3 ([#102](https://github.com/powabase-ai/powabase-ai/issues/102)) ([5be8d15](https://github.com/powabase-ai/powabase-ai/commit/5be8d1513d306a67b2620a3b340bc01b0d649a54))

## [0.12.0](https://github.com/powabase-ai/powabase-ai/compare/v0.11.0...v0.12.0) (2026-09-29)


### ⚠ BREAKING CHANGES

* **auth:** end-user JWTs may call only the 16 conversation routes: their own agent and orchestration sessions, runs and approvals. Every other /api route except inbound webhooks and docs search now requires the service role key. End-user tokens need a UUID `sub` and an `exp`. Session ids must be strings of at most 255 characters, and an end user's run may continue only an existing session of their own: it can no longer name a new session id. An end user's run can no longer set knowledge bases or stored context. Agent database tools act as the caller: end-user runs get the user's grants and RLS on the configured tables; service runs get the agent's own login with exactly its configured tables, and only agents with database tools get a login. database_query accepts only allowlisted built-in functions (matched case-sensitively), operators and casts, plus installed extensions' own operators in a configured schema, and agents with no table list reach nothing. Tool queries time out after 30 seconds. Agents may be configured only with tables and security_invoker views. Storage tools act as the end user on end-user runs, require bucket names matching ^[A-Za-z0-9_-]+$ and paths without empty, `.` or `..` segments, `%`, `\`, `?`, `#` or control characters, and never reach the internal bucket. SERVICE_ROLE_KEY must be set. New dependency: pglast.

### Features

* exact vector search for knowledge bases below the per-KB index floor ([#98](https://github.com/powabase-ai/powabase-ai/issues/98)) ([17d6d0a](https://github.com/powabase-ai/powabase-ai/commit/17d6d0a9e476aa58e1f9cb328fcf7773f30d9b1f))


### Bug Fixes

* **auth:** lock the API to the service role, and run agent data tools as the caller ([#96](https://github.com/powabase-ai/powabase-ai/issues/96)) ([f9d5661](https://github.com/powabase-ai/powabase-ai/commit/f9d56613053c82dedfa8d451fe36505d3d60cc52))

## [0.11.0](https://github.com/powabase-ai/powabase-ai/compare/v0.10.1...v0.11.0) (2026-09-24)


### Features

* **search:** scope vector search to the knowledge base and give big ones their own index ([#79](https://github.com/powabase-ai/powabase-ai/issues/79)) ([0c95b6f](https://github.com/powabase-ai/powabase-ai/commit/0c95b6fb9671deb8208624b535f185284b689314))


### Bug Fixes

* bind the whole metadata filter instead of interpolating its keys ([#81](https://github.com/powabase-ai/powabase-ai/issues/81)) ([a4f1406](https://github.com/powabase-ai/powabase-ai/commit/a4f14068d4a1748d0b77e47bc71a2445cc44f2fc))
* **search:** stop a progress hook from costing us a BM25 index ([#87](https://github.com/powabase-ai/powabase-ai/issues/87)) ([ac9a3ce](https://github.com/powabase-ai/powabase-ai/commit/ac9a3cecc2f4eaf58279a29064d38d89a0a37114))

## [0.10.1](https://github.com/powabase-ai/powabase-ai/compare/v0.10.0...v0.10.1) (2026-09-24)


### Bug Fixes

* **agents:** label a ReAct client disconnect by the phase it hit ([#86](https://github.com/powabase-ai/powabase-ai/issues/86)) ([678b288](https://github.com/powabase-ai/powabase-ai/commit/678b2886b160a8e13abe8a4e52da822e22911ec0))
* **deps:** bump powabase-agentic from 0.5.1 to 0.5.3 ([#90](https://github.com/powabase-ai/powabase-ai/issues/90)) ([a354e51](https://github.com/powabase-ai/powabase-ai/commit/a354e512280cf1acce81b40bc6cf303ac4a26ff2))

## [0.10.0](https://github.com/powabase-ai/powabase-ai/compare/v0.9.2...v0.10.0) (2026-09-23)


### Features

* persist prompt-cache writes on agent and orchestration runs ([#84](https://github.com/powabase-ai/powabase-ai/issues/84)) ([86cb206](https://github.com/powabase-ai/powabase-ai/commit/86cb206f589db1d2a0c3621055421399164020d5))

## [0.9.2](https://github.com/powabase-ai/powabase-ai/compare/v0.9.1...v0.9.2) (2026-09-23)


### Bug Fixes

* **deps:** bump powabase-agentic from 0.5.0 to 0.5.1 ([#82](https://github.com/powabase-ai/powabase-ai/issues/82)) ([841e034](https://github.com/powabase-ai/powabase-ai/commit/841e0345ad8923f38d161e29a5d5f7c6f9419c74))
* **test:** pin litellm's cost map to the wheel so the model-choice gate is hermetic ([#80](https://github.com/powabase-ai/powabase-ai/issues/80)) ([63603f5](https://github.com/powabase-ai/powabase-ai/commit/63603f59d327ee31c69f6922e7a8d508cf73ba71))

## [0.9.1](https://github.com/powabase-ai/powabase-ai/compare/v0.9.0...v0.9.1) (2026-09-21)


### Bug Fixes

* **deps:** bump powabase-agentic from 0.4.0 to 0.5.0 ([#77](https://github.com/powabase-ai/powabase-ai/issues/77)) ([4770e48](https://github.com/powabase-ai/powabase-ai/commit/4770e48afe1f951e67350418637b65aee30b4715))

## [0.9.0](https://github.com/powabase-ai/powabase-ai/compare/v0.8.0...v0.9.0) (2026-09-17)


### Features

* **kb-search:** postgres-native bm25 with a partition and index per knowledge base ([#73](https://github.com/powabase-ai/powabase-ai/issues/73)) ([7f060b9](https://github.com/powabase-ai/powabase-ai/commit/7f060b9c8f664b305d16bbb270a40ced4f908cfc))

## [0.8.0](https://github.com/powabase-ai/powabase-ai/compare/v0.7.0...v0.8.0) (2026-09-17)


### Features

* **graph_index:** bound graph expansion, ship a document outline instead ([#64](https://github.com/powabase-ai/powabase-ai/issues/64)) ([401273f](https://github.com/powabase-ai/powabase-ai/commit/401273f5b9ed6b028cacd92cfee25e0a48bfaced))


### Bug Fixes

* **deps:** bump powabase-agentic to 0.4.0 ([#75](https://github.com/powabase-ai/powabase-ai/issues/75)) ([2019bec](https://github.com/powabase-ai/powabase-ai/commit/2019becc0664182fbff7867af60e41266f2cbbd0))
* **extraction:** keep large source files from exhausting the worker ([#74](https://github.com/powabase-ai/powabase-ai/issues/74)) ([03e5303](https://github.com/powabase-ai/powabase-ai/commit/03e530398bfd936948635767e0638a32e5ecf02a))
* **kb-search:** bound the tsvector keyword fallback so a slow query cannot hang a search ([#72](https://github.com/powabase-ai/powabase-ai/issues/72)) ([eecf54c](https://github.com/powabase-ai/powabase-ai/commit/eecf54c16e8c904ba582b827e0248484bfbcf58f))

## [0.7.0](https://github.com/powabase-ai/powabase-ai/compare/v0.6.1...v0.7.0) (2026-08-13)


### Features

* **copilot:** project copilot + docs-RAG grounding ([#46](https://github.com/powabase-ai/powabase-ai/issues/46)) ([e27ed12](https://github.com/powabase-ai/powabase-ai/commit/e27ed12b59507c4522d0ec6c7ab9b05762e36ef7))


### Bug Fixes

* **copilot:** turn lock, persist-failure alternation, credit gate ([#44](https://github.com/powabase-ai/powabase-ai/issues/44)) ([180d359](https://github.com/powabase-ai/powabase-ai/commit/180d35924bcc3d2919fd966fe7e0b3e4499dcffb))
* **deps:** exclude litellm 1.92.0 and 1.92.1 ([#43](https://github.com/powabase-ai/powabase-ai/issues/43)) ([2e7ee0b](https://github.com/powabase-ai/powabase-ai/commit/2e7ee0b0d9af22313e081ea4d1ecf6820671c548))

## [0.6.1](https://github.com/powabase-ai/powabase-ai/compare/v0.6.0...v0.6.1) (2026-08-12)


### Bug Fixes

* **deps:** bump powabase-agentic to 0.3.1 ([#60](https://github.com/powabase-ai/powabase-ai/issues/60)) ([ce70b2d](https://github.com/powabase-ai/powabase-ai/commit/ce70b2d9c87b8f60b8b601f72df95a37a8ef1027))

## [0.6.0](https://github.com/powabase-ai/powabase-ai/compare/v0.5.0...v0.6.0) (2026-08-12)


### Features

* session creation with seeding + session delete ([#54](https://github.com/powabase-ai/powabase-ai/issues/54)) ([1ae64c7](https://github.com/powabase-ai/powabase-ai/commit/1ae64c7ad953e7a507ee9e30f90f1dab9e1b912d))

## [0.5.0](https://github.com/powabase-ai/powabase-ai/compare/v0.4.0...v0.5.0) (2026-08-11)


### Features

* **indexing:** bound the retry loop and fence every terminal write ([#50](https://github.com/powabase-ai/powabase-ai/issues/50)) ([975be6e](https://github.com/powabase-ai/powabase-ai/commit/975be6ea7ebe90ca619ee3b629c36387ba95e2c3))

## [0.4.0](https://github.com/powabase-ai/powabase-ai/compare/v0.3.1...v0.4.0) (2026-08-07)


### Features

* **agents:** runtime knowledge base references on run/stream ([#42](https://github.com/powabase-ai/powabase-ai/issues/42)) ([78f4d72](https://github.com/powabase-ai/powabase-ai/commit/78f4d72bf948825831904265b765e57c2f8b8e05))

## [0.3.1](https://github.com/powabase-ai/powabase-ai/compare/v0.3.0...v0.3.1) (2026-08-06)


### Bug Fixes

* **ci:** sync uv.lock on the release PR so the image can build ([#39](https://github.com/powabase-ai/powabase-ai/issues/39)) ([84e6419](https://github.com/powabase-ai/powabase-ai/commit/84e6419c32a69ddaaadaf2ece101c9e40645bed9))

## [0.3.0](https://github.com/powabase-ai/powabase-ai/compare/v0.2.0...v0.3.0) (2026-08-06)


### Features

* **agents:** add MCP server tools-discovery endpoint ([#30](https://github.com/powabase-ai/powabase-ai/issues/30)) ([65b57ae](https://github.com/powabase-ai/powabase-ai/commit/65b57aea06fa1fcc189288449f91a728065eafb4))


### Bug Fixes

* **deps:** bump gunicorn from 25.1.0 to 26.0.0 ([#18](https://github.com/powabase-ai/powabase-ai/issues/18)) ([5ffa1a2](https://github.com/powabase-ai/powabase-ai/commit/5ffa1a2d043d56521179d446aa458dc8805b75e5))
* **deps:** bump pyjwt from 2.11.0 to 2.13.0 ([#16](https://github.com/powabase-ai/powabase-ai/issues/16)) ([82e2840](https://github.com/powabase-ai/powabase-ai/commit/82e2840dc0cdf496f65f22362b25958bb7009a13))
* **deps:** update bm25s[core] requirement from &gt;=0.2.0 to &gt;=0.3.10 ([#17](https://github.com/powabase-ai/powabase-ai/issues/17)) ([fb1723c](https://github.com/powabase-ai/powabase-ai/commit/fb1723cd0d1510eaf7ef5c0085d7b13c546769ea))

## [0.2.0](https://github.com/powabase-ai/powabase-ai/compare/v0.1.3...v0.2.0) (2026-08-05)


### Features

* rate-limit handling for Firecrawl/Exa with pacing, Retry-After re-queue, and sources.error_code ([7b46bae](https://github.com/powabase-ai/powabase-ai/commit/7b46baeb71ff54a0e6110ecb0074c3cb5957baa6))


### Bug Fixes

* **ci:** re-run the title check when the head moves ([#33](https://github.com/powabase-ai/powabase-ai/issues/33)) ([23d3cad](https://github.com/powabase-ai/powabase-ai/commit/23d3cad7c18aa209107bdbcf13bfa2aae8e9f33b))


### Documentation

* add a contributing guide ([#31](https://github.com/powabase-ai/powabase-ai/issues/31)) ([e3d4547](https://github.com/powabase-ai/powabase-ai/commit/e3d4547d85f2916f0660136ff37231dfebb228a9))

## [0.1.3](https://github.com/powabase-ai/powabase-ai/compare/v0.1.2...v0.1.3) (2026-08-05)


### Bug Fixes

* **deps:** powabase-agentic 0.2.0 ([#27](https://github.com/powabase-ai/powabase-ai/issues/27)) ([2b61809](https://github.com/powabase-ai/powabase-ai/commit/2b61809aa55fa29127c4f4e8b9a1c615c1f79608))

## [0.1.2](https://github.com/powabase-ai/powabase-ai/compare/v0.1.1...v0.1.2) (2026-08-05)


### Bug Fixes

* **deps:** pystemmer 3.1.0, which has a linux/arm64 wheel ([#24](https://github.com/powabase-ai/powabase-ai/issues/24)) ([78d3235](https://github.com/powabase-ai/powabase-ai/commit/78d3235056cd8e0c368dfe6204c3a88eda551a18))

## [0.1.1](https://github.com/powabase-ai/powabase-ai/compare/v0.1.0...v0.1.1) (2026-08-05)


### Bug Fixes

* **build:** take the agentic version from uv.lock, not a build-arg ([#21](https://github.com/powabase-ai/powabase-ai/issues/21)) ([558520d](https://github.com/powabase-ai/powabase-ai/commit/558520d4b83c82cd4c00ecee9454f244cac438a1))
* **deps:** bump powabase-agentic from 0.1.0rc2 to 0.1.0rc3 ([#14](https://github.com/powabase-ai/powabase-ai/issues/14)) ([df067bf](https://github.com/powabase-ai/powabase-ai/commit/df067bf8933cae876178e59eaf0c54e8ae89b4b5))
* **deps:** declare dev tooling as a PEP 735 dependency-group ([#5](https://github.com/powabase-ai/powabase-ai/issues/5)) ([dad12fd](https://github.com/powabase-ai/powabase-ai/commit/dad12fd3c738554df7b81c89fb30d7c19d9f136c))
* **deps:** request the rerankers extra so the lock carries zeroentropy ([#19](https://github.com/powabase-ai/powabase-ai/issues/19)) ([5fbc4d2](https://github.com/powabase-ai/powabase-ai/commit/5fbc4d2ed560bddb97fe5af663d44063650ca7a0))
* flow orchestration-hook + compaction-settings fixes; pin powabase-agentic 0.1.0rc2 ([#1](https://github.com/powabase-ai/powabase-ai/issues/1)) ([c899c9f](https://github.com/powabase-ai/powabase-ai/commit/c899c9f2a3ce1c5a335a169c28f7f22aceb0546b))


### Documentation

* correct published image name + two dead API routes; clarify the stack pulls this image ([5564337](https://github.com/powabase-ai/powabase-ai/commit/5564337ce31b9a3b52ccdf8a9bb8ed73704e8ba6))
