# Hosting the web app on Render

These steps put the web app online at a public address such as
`https://cs675-web.onrender.com`. Render builds the [Dockerfile](Dockerfile) in this
repository, so nothing needs to be installed on your computer.

Render's limits and prices below were checked in December 2026. See
[render.com/pricing](https://render.com/pricing) for current ones.

- [Before you start](#before-you-start)
- [Option A: deploy from GitHub (recommended)](#option-a-deploy-from-github-recommended)
- [Option B: deploy the Docker Hub image](#option-b-deploy-the-docker-hub-image)
- [Environment variables](#environment-variables)
- [Check that it works](#check-that-it-works)
- [Free plan limits](#free-plan-limits)
- [Keep the calendar and news between restarts (paid)](#keep-the-calendar-and-news-between-restarts-paid)
- [Updating the site](#updating-the-site)
- [Troubleshooting](#troubleshooting)

## Before you start

You need:

- a GitHub account that can open `av477/cs675_milestone_project`
- a Render account: sign up at [render.com](https://render.com), most easily with GitHub

The site has no login. Anyone with the link can view it and press **Refresh data**.

## Option A: deploy from GitHub (recommended)

Render rebuilds and redeploys the site every time you push to the branch.

1. In the Render dashboard, click **New → Web Service**.
2. Under **Git Provider**, connect GitHub and pick `av477/cs675_milestone_project`.
   If it isn't listed, open the GitHub settings for the Render app and give it access to
   this repository.
3. Fill in the form:

   | Field | Value |
   |---|---|
   | Name | `cs675-web` (becomes part of the address) |
   | Region | the one closest to your visitors |
   | Branch | `Fast-Api-Web` (or `main` once the web app is merged there) |
   | Language | **Docker** |
   | Dockerfile Path | `./Dockerfile`, if the form asks for it |
   | Root Directory | leave empty, if the form shows it |
   | Compute plan | **Free** to start |

   Leave any build, start or Docker command empty: the Dockerfile already has them.
4. Open **Advanced** and set the **health check path** to `/health`.
5. Add any [environment variables](#environment-variables) you want. None are required.
6. Click **Deploy web service** and follow the log. When the service is live, open the
   address shown at the top of its page.

If the repository is public, you can paste its URL under **Public Git Repository** instead
of connecting GitHub. Render then does **not** redeploy when you push.

## Option B: deploy the Docker Hub image

Use this to run the image that the GitHub Actions workflow has already built and tested. It
needs a successful workflow run first (see the repository's **Actions** tab).

1. In the Render dashboard, click **New → Web Service → Existing Image**.
2. Enter the image URL, with your Docker Hub user name:

   ```text
   docker.io/<your-docker-hub-user>/cs675-web:Fast-Api-Web
   ```

   The tag is the branch name, **including its capital letters**. `latest` exists only after
   the workflow has run on `main`.
3. If the Docker Hub repository is private, add a credential with your Docker Hub user name
   and a personal access token.
4. Click **Connect**, then set the name, region, plan, health check path (`/health`) and
   environment variables as in Option A, and deploy.

Render does **not** redeploy by itself when a new image is pushed. See
[Updating the site](#updating-the-site).

## Environment variables

Add these when you create the service, or later on its **Environment** page. All are optional.

| Variable | Default | What it does |
|---|---|---|
| `SEC_USER_AGENT` | off | Adds SEC filings. The SEC asks for a contact, e.g. `Jane Doe jane@example.com` |
| `FINNHUB_API_KEY` | off | Adds Finnhub's earnings calendar and news (free key from finnhub.io) |
| `CALENDAR_HOURS` | 8 | Hours between earnings-calendar refreshes |
| `NEWS_MINUTES` | 30 | Minutes between news refreshes |
| `NEWS_KEEP_DAYS` | 14 | News older than this is deleted (`0` keeps everything) |
| `DAYS_AHEAD` | 120 | How far ahead to look for earnings dates |

- **Don't set `PORT`.** Render provides it and the app uses it.
- **Don't set `LISTENER_DB` or `APP_ROOT`.** The Dockerfile already does.
- Keep API keys in Render only. Never commit them to GitHub.

## Check that it works

Replace the address with your own:

1. `https://cs675-web.onrender.com/health` shows `{"ok":true}`.
2. The home page opens, and the tabs show their tables and charts.
3. **Upcoming earnings** may say "Calendar updated never" at first. The app fetches news and
   then scans the calendar, which takes a few minutes. Reload the page after that.
4. `/api/status` shows when the calendar and news were last updated, and any refresh error.

## Free plan limits

| Limit | What it means here |
|---|---|
| Sleeps after 15 minutes without visitors | The next visit takes about a minute to load |
| 750 hours a month per workspace | Enough for one service running all month |
| 512 MB memory, 0.1 CPU | Pages and refreshes are slower than on your computer |
| 5 GB outbound bandwidth a month (Hobby workspace) | Shared by all your Render services |
| No persistent disk | The calendar and news are lost on every restart, sleep or redeploy, then downloaded again |

The refresh runs only while the app is awake. The research results (tables, charts and
findings) are part of the image, so they are never lost.

## Keep the calendar and news between restarts (paid)

1. Change the service to a paid plan. The smallest is $7 a month (512 MB memory) and doesn't
   sleep.
2. On the service's **Disk** page, add a disk:

   | Field | Value |
   |---|---|
   | Mount path | `/app/state` |
   | Size | 1 GB ($0.25 per GB a month) |

3. After the redeploy, press **Refresh data** and wait for it to finish. Then restart the
   service and check that the update times on **Upcoming earnings** are still there.

Good to know:

- A disk can be made larger later, but not smaller.
- With a disk, the site is down for a few seconds during each deploy, and it can run only one
  instance.
- The app runs as a non-root user, and Render's documentation doesn't say whether such a user
  can write to a disk. This hasn't been tested, which is why step 3 matters. If it fails, see
  [Troubleshooting](#troubleshooting).

## Updating the site

| How you deployed | To publish a change |
|---|---|
| Option A, GitHub connected | Push to the branch; Render redeploys |
| Option A, public URL | Push, then use **Manual Deploy** in Render |
| Option B, Docker Hub image | Push, wait for the GitHub Actions run to pass, then **Manual Deploy → Deploy latest reference** |

For Option B, the service's **Settings** page also has a deploy hook: a private URL that
starts a deploy when it is called. Treat it like a password.

## Troubleshooting

| Problem | What to do |
|---|---|
| Repository or branch isn't listed | Give the Render GitHub app access to the repository, then reload the form. The branch is `Fast-Api-Web`, with capitals |
| Render asks for a build or start command | Language isn't set to **Docker** |
| Build can't find the Dockerfile | Check that Branch is `Fast-Api-Web` and Root Directory is empty |
| Image not found (Option B) | Check the tag's capital letters, that the workflow run passed, and the credential if the image is private |
| Deploy never becomes healthy | Check that the health check path is `/health` and that you haven't set `PORT`; then read the service's logs |
| First page takes about a minute | Normal on the free plan: the app was asleep |
| "Calendar updated never" doesn't go away | Open `/api/status` and the logs. Nasdaq or Yahoo may be refusing requests from Render's servers; both endpoints are unofficial. A `FINNHUB_API_KEY` adds another source |
| `unable to open database file` or `readonly database` after adding a disk | The app's user can't write to the disk. Remove the disk to get the site working again; the fix is a Dockerfile change to the disk folder's ownership at startup |
| Service restarts with an out-of-memory message | Move to a plan with more memory |

For running the app locally, its pages and its API, see [webapp/README.md](webapp/README.md).
