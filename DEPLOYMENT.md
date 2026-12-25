# Put Kaveri AI online

Do the steps in this order. The API and the website need each other's address, so step 4 returns to Render once.

## 1. Supabase

1. Open your project, then **SQL Editor, New query**. Paste all of `supabase/setup.sql` and press **Run**. Running it again is safe.
2. Open **Settings, API Keys** and keep these three values ready:

| In Supabase | Used on Render as |
| --- | --- |
| Project URL, `https://YOUR-REF.supabase.co` | `KAVERI_SUPABASE_URL` |
| Publishable key (or `anon`) | `KAVERI_SUPABASE_PUBLISHABLE_KEY` |
| Secret key (or `service_role`) | `KAVERI_SUPABASE_SERVICE_ROLE_KEY` |

The third one opens the whole database. It goes only into Render.

## 2. API on Render

1. Choose **New, Blueprint** and pick the `File_Tune_It` repository. Render reads `render.yaml`.
2. Fill in what it asks for:

| Name | Value | Needed |
| --- | --- | --- |
| `KAVERI_FRONTEND_URL` | Website address, for example `https://YOUR-PROJECT.vercel.app`. A guess is fine; step 4 corrects it | Yes |
| `KAVERI_SUPABASE_URL`, `_PUBLISHABLE_KEY`, `_SERVICE_ROLE_KEY` | From step 1 | Yes |
| `KAVERI_GOOGLE_CLIENT_ID` | Google web client ID, ends in `.apps.googleusercontent.com`. The client secret is not used | For Google sign-in |
| `KAVERI_RAZORPAY_KEY_ID`, `KAVERI_RAZORPAY_KEY_SECRET` | Razorpay, Account & Settings, API keys | For paid plans |
| `KAVERI_RAZORPAY_WEBHOOK_SECRET` | Long random text you make up. You type it again in step 6 | For paid plans |
| `RESEND_API_KEY`, `EMAIL_FROM` | From resend.com, for welcome and contact emails | Optional |

A Blueprint creates `KAVERI_ADMIN_TOKEN`, `KAVERI_VAULT_KEY` and `KAVERI_PROXY_SECRET` for you. Never change the vault key later: saved keys could no longer be read.

### If you chose New, Web Service instead

Render then fills in an example Start Command, `gunicorn your_application.wsgi`. Delete it and use these:

| Field | Value |
| --- | --- |
| Language | `Python 3` |
| Branch | `main` |
| Root Directory | leave empty |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `uvicorn app.main:app --host 0.0.0.0 --port $PORT --no-proxy-headers` |
| Health Check Path (Advanced) | `/api/health` |

Add every name from the table above, plus these four: `PYTHON_VERSION` = `3.12.8`, and three different long random texts for `KAVERI_ADMIN_TOKEN`, `KAVERI_VAULT_KEY` and `KAVERI_PROXY_SECRET`.

3. When it is live, open `https://YOUR-API.onrender.com/api/health`. It must show `"ok":true` and `"database_connected":true`.

## 3. Website on Vercel

1. Choose **Add New, Project** and import `File_Tune`. Leave the build settings alone.
2. Add these variables, then deploy:

| Name | Value |
| --- | --- |
| `BACKEND_URL` | `https://YOUR-API.onrender.com`, without a slash at the end |
| `KAVERI_PROXY_SECRET` | Copy it from Render, Environment |
| `NEXT_PUBLIC_SITE_URL` | Website address |

The first build works without them, but sign-in only works once they are set. They are read during the build, so **redeploy after changing one**.

## 4. Join the two

1. On Render, set `KAVERI_FRONTEND_URL` to the exact website address, without a slash at the end.
2. In Supabase, **Authentication, URL Configuration**: set *Site URL* to the website address and add `https://YOUR-WEBSITE/reset-password` to *Redirect URLs*.

## 5. Google sign-in

In Google Cloud Console, open **Google Auth Platform, Clients** and your web client:

1. *Authorised JavaScript origins*: add the website address, and `http://localhost:3000` for tests. No path and no slash at the end.
2. *Authorised redirect URIs*: nothing is needed.
3. **Branding**: add the app name, support email, the website, `/privacy` and `/terms`.
4. **Audience**: press **Publish app**. Until then only test users can sign in.

You do not need to turn on the Google provider in Supabase.

## 6. Razorpay

1. **Account & Settings, Webhooks, Add new webhook**
   - URL: `https://YOUR-API.onrender.com/api/billing/webhook`
   - Secret: the same text as `KAVERI_RAZORPAY_WEBHOOK_SECRET`
   - Events: `payment.captured`, `order.paid`, `refund.processed`
2. Check that your website is listed as an approved website in Razorpay. Live payments from other addresses are refused.
3. Try it first with **test mode** keys (`rzp_test_...`) on Render, then change to the live keys.

A refund is made in the Razorpay dashboard. The full refund ends the plan by itself.

## 7. Try it

1. Create an account and connect Hugging Face and Kaggle.
   - Hugging Face token: type *Write*, or fine-grained with write access to your repositories **and** "Make calls to Inference Providers". One token does both jobs. If it lacks the second right, choose *Edit permissions* on Hugging Face, tick it, and press **Check again** in Kaveri; the token stays the same.
   - Kaggle: a token from kaggle.com/settings. The phone number must be verified on that page, or Kaggle gives no GPU and no internet, and training stops while installing packages.
2. Choose the smallest model, add a file with 10 or more questions and answers, and start on Kaggle.
3. Make an assistant from a price list, publish it, and ask it something.
4. On Render choose **Manual Deploy, Restart service**, sign in again, and check that everything is still there.
5. Open `/admin` with the `KAVERI_ADMIN_TOKEN` value.

## Good to know

- **Render's free plan sleeps** after 15 minutes. The next visitor waits up to a minute, and Razorpay may have to send its message again. Use a paid instance once people pay you.
- **Sign-up does not check who owns an email address.** The first Google sign-in with that address turns off an earlier password. Add email confirmation before you grow.
- **Training on Kaggle** calls this API once to collect the Hugging Face key, so the API must be reachable from the internet. On your own computer, Kaveri collects the finished model from Kaggle instead; keep it running.
- **Uploads** through the website can be up to 4 MB, a Vercel limit. Larger data can come from Hugging Face or Kaggle.

## If something is wrong

| What you see | What to do |
| --- | --- |
| Render stops with "Set these environment variables" | Add the names it lists |
| The website says it is not connected to its server | Add `BACKEND_URL` and `KAVERI_PROXY_SECRET` on Vercel, then redeploy |
| Render: `No module named 'your_application'` | The Start Command is still the example; see step 2 |
| "The server is starting up" | Wait a minute; the free server was asleep |
| Google shows `origin_mismatch` | Step 5, point 1. Changes can take a few minutes |
| "Could not open your storage" | Run `setup.sql`, and check the service role key |
| Paid, but still on Free | Check the webhook in Razorpay and its secret |
| An agent says Hugging Face refused | The token lacks "Make calls to Inference Providers", or the monthly credit is used up |
