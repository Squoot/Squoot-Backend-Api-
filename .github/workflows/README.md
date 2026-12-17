# CI/CD — squoot_AI (concierge)

`ci.yml` runs on every PR and push to `main`: ruff, ruff format --check, mypy, pytest. `deploy.yml`
has two independent paths:

- **Build + dev** — **manual only**. A merge to `main` deploys nothing: merges accumulate, and
  one run ships the batch (same model as `squoot`'s `deploy-backend.yml`). Actions → **Deploy
  (squoot_AI)** → **Run workflow**, from `main`, with `sha` empty. It builds and publishes the
  three Dockerfile targets (`api`, `worker`, `voice`) at the tip of `main`, gated on `ci.yml`
  passing first (FR-003/INV-001 — `deploy.yml` calls `ci.yml` via `workflow_call`, so the two
  checks cannot drift), then deploys them to the `dev` ECS services (FR-007) via the reusable
  `_deploy-ecs.yml` job. A run from any other branch fails at once (the ECR push role trusts
  `main` only). A run on a SHA already in ECR skips the build and redeploys that image.
- **Promote** — deploys an image that build+dev already published, without rebuilding it
  (A4/FR-010/FR-011). See [Promote a previously published image](#promote-a-previously-published-image-33)
  below. Only build + dev builds, so only a commit that was deployed to dev can be promoted.

Authentication is OIDC only — see the comment block in `deploy.yml` above the
`configure-aws-credentials` step for the mechanics. No long-lived AWS credential is ever stored in
this repo (INV-003).

## One-time setup required before any of this can go green

**As of now, none of this is configured** — no environments, no repo variables, no repo secrets,
no branch protection exist on `Orkateq/squoot_AI`. Until it is, `deploy.yml` fails fast at the
`configure-aws-credentials` (assume-role) step. That is the intended dormant state, not a bug: a
manual run starts the workflow, and the workflow correctly refuses to push anywhere without an
identity to assume.

1. **Repo variables** (Settings → Secrets and variables → Actions → Variables):
   - `AWS_REGION` = `us-east-1`
   - `ECR_REGISTRY` = `942852434391.dkr.ecr.us-east-1.amazonaws.com` (the shared-services
     registry account — this repo's dev account, `<dev-account-id>`, pulls cross-account; it does not
     own the registry)

2. **Repo secret:**
   - `AWS_ECR_PUSH_ROLE` — the ARN of an IAM role in the registry account that this repo's OIDC
     identity (`repo:Orkateq/squoot_AI:*`, or scoped further to `ref:refs/heads/main`) is trusted
     to assume, with permission to push to the three ECR repositories below. It is a role ARN, not
     a credential — see the comment in `deploy.yml`.

3. **Environments**, named **exactly** `dev`, `staging`, `prod` — no other spelling. The AWS OIDC
   trust policy on the deploy role(s) grants `environment:dev|staging|prod`; an environment named
   e.g. `production` does not match that condition and `assume-role` fails, silently to anyone who
   didn't know to look for the exact string. Each environment needs:
   - `AWS_DEPLOY_ROLE` (secret) — the role the ECS deploy workflow assumes for that environment.
   - `ECS_CLUSTER` (variable) — the target cluster name.
   - **Required reviewers** on `prod` — this is what gates a prod deploy on human authorization
     (FR-014), not just on the workflow running.

   `deploy.yml` consumes all three environments: `dev` on a no-argument dispatch from `main`,
   `staging`/`prod` only via a promote (release tag or `workflow_dispatch` with `sha` — see
   [Promote a previously published image](#promote-a-previously-published-image-33) below). Until
   `staging`/`prod` are configured, a promote to either fails cleanly at `configure-aws-credentials`,
   same dormant-by-default behavior as `dev` has today.

4. **Branch protection on `main`** — not yet configured. Required status checks should include
   `ci.yml`'s `check` job, so a PR cannot merge with CI red.

## Traps that have bitten this pattern before (sibling repos)

- **Environment name must be exact.** `dev`/`staging`/`prod`, nothing else. This is documented
  here because it's easy to type `production` out of habit and get a confusing `assume-role`
  failure with no obvious cause.
- **PassRole in squoot_IaC.** CI's `RegisterTaskDefinition` fails on `iam:PassRole` unless the
  concierge's ECS task/execution role ARNs are in `local.deploy_passrole_arns` — a separate
  failure mode from the OIDC assume-role step above, and easy to mistake for it.
  `docs/DEPLOYMENT.md` item 8 lists this as outstanding, but it is in fact **already done**:
  `squoot_IaC/envs/dev/main.tf` includes `module.svc_agents` and `module.svc_workers`
  execution/task role ARNs in that local. Verified 2026-08-19 — no action needed for dev.

## Registry prerequisites (owned by squoot_IaC, not this repo)

`deploy.yml`'s build matrix pushes **two** ECR repositories in the registry account:

| Target | Repository | Tag |
| ------ | ---------- | --- |
| `api` | `squoot/agents` | `api-<sha>` |
| `worker` | `squoot/agents` | `worker-<sha>` |
| `voice` | `squoot/voice` | `voice-<sha>` |

`api` and `worker` share `squoot/agents` — one runtime stage, two commands. **`voice` is its own
repository**, not a tag of `agents`: squoot_IaC's `ecr_repositories` is
`["be", "py", "agents", "voice"]` and its comment is explicit — voice "is a separate image from
agents, not a tag of it", because pipecat/aiortc/silero must never bloat the text API's layers.

Both repositories are `IMMUTABLE`-tagged, so a given `<target>-<sha>` is pushed exactly once.
Re-running a build for an already-published SHA fails by design — that is build-once-promote (A4)
enforced by the registry, not a flake, and it is what makes the promote path safe.

squoot_IaC owns creating these (`global/org`), and authorizes this repo to push via
`image_push_repos = ["squoot", "squoot_AI"]`. `deploy.yml` fails cleanly with an ECR "repository
does not exist" error if they are absent, rather than attempting to create them (A3).

## Deploy to dev (`_deploy-ecs.yml`, sub-issue #35)

After the build matrix pushes all three images, `deploy.yml` calls the reusable
`_deploy-ecs.yml` job twice — once per deployed target:

| Target | ECS service | Container |
| ------ | ----------- | --------- |
| `api` | `squoot-dev-agents` | `agents` |
| `worker` | `squoot-dev-workers` | `workers` |
| `voice` | `squoot-dev-voice` | `voice` (only when `voice_enabled = true`) |

`_deploy-ecs.yml` is modelled directly on
`squoot/.github/workflows/_deploy-ecs.yml` (same inputs, same steps, OIDC via
`secrets.AWS_DEPLOY_ROLE` + `vars.AWS_REGION`, `environment: <name>` for the FR-014 gate) with one
difference: it has **no `migrate` step** — this service has no database migrations of its own, so
there is nothing to gate the service update on.

It fetches the running task definition, renders in the new image, and rolls the service with
`aws-actions/amazon-ecs-deploy-task-definition@v2` and `wait-for-service-stability: true`. That
wait is what makes FR-008 true: `update-service` alone reports success the moment the update is
*accepted*, before ECS has even tried to start the new tasks — the wait blocks until they are
actually running and healthy. FR-009/INV-004 (a failed deploy leaves the previous revision
serving) is not separate machinery; it falls out of ECS rolling-deployment semantics — the old
task set is never torn down until the new one is confirmed stable, so a deploy that fails the
wait simply leaves the old revision as the one still serving.

**`voice` deploys like the other two.** squoot_IaC now provisions `svc_voice`
(`envs/dev/main.tf`, IaC commit `9e00de8` "UDP media path and voice service, deployed switched
off") as `squoot-dev-voice`, container `voice`, on the same `modules/ecs-service` pattern with an
NLB media path for WebRTC UDP.

That service is created only when **`voice_enabled = true`** in the IaC. While it is `false`, the
`deploy-voice` job fails at `describe-task-definition`/`describe-services` with a clear "not
found" — the honest failure. It deliberately does not skip itself, because a skipped job reports
green and would let a voice image look deployed when no voice service exists.

### Not yet verified end-to-end

As of 2026-08-19 the dev account (`<dev-account-id>`) has no ECR repositories and no ECS cluster in
`us-east-1` — TC-008/009/010/011/012/016 cannot be observed against a real deploy yet.
`_deploy-ecs.yml`'s correctness here is established by inspection against
`squoot/.github/workflows/_deploy-ecs.yml`, a job already proven in production for the backend and
both frontends, not by a run of this repo's own pipeline. Likewise no Release has ever been cut in
`Orkateq/squoot_AI`, so the `agents-v*` tag convention is established here but unexercised. Once
`squoot_IaC`'s `voice-and-agents-delivery` provisions the registry and cluster, `staging`/`prod`
environments and their `AWS_DEPLOY_ROLE`/`ECS_CLUSTER` are configured (see the one-time setup
above), and the first real merge to `main` lands, promoting that commit via a release tag or via
`workflow_dispatch` is what actually exercises this path.
