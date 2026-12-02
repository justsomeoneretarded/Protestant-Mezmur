# Automatic YouTube Uploads

The normal workflow can generate videos and upload them to your own YouTube
channel. Uploading is enabled by default for manual and reusable generation runs:
videos start **Unlisted**, then switch to **Private** when their native publication
schedule is applied. They become **public at 06:00, 14:00 and 22:00 Ethiopia time (EAT, UTC+3) each day**, with at most one video per slot. Google OAuth is required
for uploading; open-source transcription and rendering still run on GitHub Actions.
An API key or service account cannot replace channel-owner authorization.

## Browser-Only One-Time Setup

Use the Google account that manages the intended YouTube channel. Never paste
real credentials into chat, source files, repository variables or public artifacts.

1. Create or select **Rehoboth Mezmur** in [Google Cloud](https://console.cloud.google.com/projectcreate).
   If you already created it, reuse it; do not create another project.
2. Enable [YouTube Data API v3](https://console.cloud.google.com/apis/library/youtube.googleapis.com)
   in that project. The button becomes Manage when enabled.
3. Open [Google Auth Platform](https://console.cloud.google.com/auth/overview),
   click Get started, and enter the app name **Rehoboth Mezmur** and your support email.
4. Choose **External** audience, enter your contact email, accept the terms and Create.
   In Audience, add your own channel account under Test users if the app is in Testing.
5. Complete the app name, support email, homepage URL and privacy URL in Branding.
   [The exact values and free Pages setup are listed here](oauth-branding.md).
   For unattended use, set the app's publishing status to **In production** before
   issuing the long-term token; complete verification if Google requires it.
   Testing-mode grants can expire quickly and need reauthorization.
6. Under Clients, create an OAuth client of type **Web application**.
   Name it **Rehoboth GitHub Uploader**. Leave JavaScript origins empty and add
   this exact Authorized redirect URI (no trailing slash):

   ```text
   https://developers.google.com/oauthplayground
   ```

7. Create the client and keep its Client ID and Client secret private.
8. Open [Google OAuth Playground](https://developers.google.com/oauthplayground/).
   Open its gear/settings, keep Google endpoints and Server-side flow, choose
   **Access type: Offline**, **Force prompt: Consent Screen**, and check
   **Use your own OAuth credentials**. Enter your own Client ID and secret.
   Without this setting, Playground tokens are revoked after 24 hours.
9. In Step 1, enter this scope in the custom scopes field and click Authorize APIs:

   ```text
   https://www.googleapis.com/auth/youtube.force-ssl
   ```

10. Sign in, select the intended YouTube channel / Brand Account when prompted,
    and approve access to your own application.
11. In Playground Step 2, click **Exchange authorization code for tokens**.
    Use the **Refresh token**, not the Access token. Never share a credential
    link containing tokens or send the values in chat.
12. In this repository's Settings > Secrets and variables > Actions > Secrets,
    create **YOUTUBE_OAUTH_JSON** with this JSON, replacing all three values
    directly in GitHub's secret editor:

    ```json
    {
      "client_id": "YOUR_CLIENT_ID",
      "client_secret": "YOUR_CLIENT_SECRET",
      "refresh_token": "YOUR_REFRESH_TOKEN"
    }
    ```

13. Switch YouTube to the intended channel and open
    [Advanced settings](https://www.youtube.com/account_advanced) for its **UC... Channel ID**.
14. In the repository's Actions **Variables** tab, create **YOUTUBE_CHANNEL_ID**
    containing that ID, not the channel name or @handle.
15. Automatic workflow uploads always use **thumbnail D**, with text on the left
    and a large circular portrait on the right. Keep your existing Telegram secrets unchanged.
16. Run Generate Mezmur Videos on main and leave Automatically upload finished
    videos to YouTube checked (the default). For an initial test, use one song.

## Local Authorization Alternative

The existing helper is optional, for a computer with Python. Unlike the browser
method above, it needs a **Desktop app** OAuth client JSON:

```bash
python -m pip install -e '.[upload]'
python scripts/youtube_authorize.py --client-secrets /path/to/client_secret.json
gh secret set YOUTUBE_OAUTH_JSON < .runtime/youtube-oauth.json
```

It binds its browser callback to 127.0.0.1, uses PKCE/offline access and creates
a mode-0600 .runtime/youtube-oauth.json file. Never commit it. The printed UC...
channel ID is public; the client secret and refresh token must remain private.
A refresh token is not guaranteed to last forever. Testing-mode grants can
expire quickly; Google may revoke grants or require reauthorization. For unattended
use, configure your app's publishing status appropriately and complete any required
verification. A refresh failure requires running the authorization script again
with a new output path and updating the secret.

The scope is `youtube.force-ssl` for channel ownership checks and managing the
uploaded video's publication status and uploading its timed Amharic caption track.
The existing scope already supports captions; no extra secret or authorization step is required.
No Google password is stored. API quotas, channel upload limits, account restrictions
and copyright enforcement still apply. Only process/publish audio you have rights to use.

## Generate and Upload

For automatic generation, use [cron-job.org's external scheduler](external-scheduler.md)
to send a workflow-dispatch request at 04:00, 12:00 and 20:00 Ethiopia time, giving generation
about two hours before each release. The saved request selects one new song and enables
uploading. Update the existing job in cron-job.org; a repository commit cannot change its schedule.
An older three-hour trigger still obeys the three-publications-per-day limit but can grow the queue.
GitHub's built-in cron is intentionally not enabled.
Repository changes alone do not create or activate the external account's job.
Manual runs still respect an unchecked Upload box.

In **Actions > Generate Mezmur Videos > Run workflow**, select `main` and leave
**Automatically upload finished videos to YouTube** (`upload_youtube`) checked.
It is enabled by default; uncheck it to generate downloadable artifacts without posting.

The workflow checks configuration before downloading/rendering songs. Once all
song jobs and progress finalization succeed, it calls the publisher. Existing
video/lyrics/thumbnail artifacts remain available if a later upload fails.
Unchecked means no YouTube authorization or upload occurs.

Every workflow upload explicitly selects **thumbnail-d.jpg**: frameless left-side
text and a large right-side circular portrait. This applies to external dispatches,
manual generation, and the upload-only workflow. Repository variable
`YOUTUBE_THUMBNAIL` cannot change this selection. All four files remain available
in the artifact. If no artist photo was confirmed, the renderer's existing text
fallback still applies; no unverified portrait is invented. Standalone local CLI
uploads default to d; explicit local overrides remain available.
The workflow always requests the 06:00, 14:00 and 22:00 EAT public queue. A previously configured
YOUTUBE_PRIVACY variable no longer changes workflow behavior.

Every new scheduled video initially uploads as **Unlisted**, with the recommended title,
description, tags, Music category, Amharic metadata/audio language and the existing
not-made-for-kids setting. It uploads one selected thumbnail and **automatically uploads
`subtitle.srt` as a timed Amharic caption track**, named Amharic lyrics (Rehoboth Mezmur).
This file is generated from the same main lyric text and line-display windows as the
burned-in lyrics, including their short display lead and the video's end boundary.
It contains **Amharic script only**, never English or romanized Amharic lyric lines,
and no karaoke styling, next-line preview or title/artist overlays.
Generation and upload validation both reject non-Ethiopic lyric letters instead of
silently stripping or translating words. SRT cue numbers, timestamps and punctuation remain.
The video burns in larger Amharic lyrics only, retaining word highlighting and the next-line preview.
Romanized lyrics remain in the description subject to the existing description size limit. Alternative sung-line
and romanized SRTs remain in `captions/` for manual use; only one Amharic track is
uploaded automatically. Older complete kits can use `captions/am.srt` as a fallback.

Before the first upload, the uploader shuffles newly selected songs once and saves
each distinct UTC publishAt slot on mezmur-state with status queued. The only daily
release slots for future uploads are **06:00, 14:00 and 22:00 Ethiopia time (EAT, UTC+3)**,
eight hours apart, including overnight. The API timestamps are 03:00, 11:00 and
19:00 UTC. One video uses one slot; extra songs spill into following days.
For example, four new songs planned at 07:00 EAT get 14:00 and 22:00 that day,
then 06:00 and 14:00 the next day. Already scheduled videos keep their existing
deadlines; this change applies only to future reservations.

New reservations need at least 15 minutes of lead time. A run finishing too late
for a slot uses the next available one. Batches append after the last saved future
reservation for this channel, including unfinished uploads. The saved random order
and future deadlines survive retries; completed replays do not use another slot.
Other destination channels have independent queues. Previously accepted schedules
are preserved; Studio changes and videos scheduled outside this app are not synchronized.

Each video, thumbnail and timed Amharic captions are uploaded before its reserved
publishAt is applied through **YouTube's built-in scheduler**. YouTube handles the
release; the Actions runner does not wait until publication. The external scheduler
starts generation only. Run summaries show EAT first, followed by GMT; machine-readable receipts use UTC.
[YouTube requires private status for scheduling](https://developers.google.com/youtube/v3/docs/videos#status.publishAt),
so the existing sequence remains **Unlisted upload -> Private + publication time -> Public**.
Receipt privacy is the status observed when the run finished, not live Studio status.

If an unfinished upload misses its deadline, it moves to the next available daily
slot after the future queue. The uploader never submits a past publishAt that
could publish immediately. If YouTube already published the video, recovery records
that outcome without making it private again. Completed uploads are not rescheduled.

Only verified, aligned lyric videos are eligible. Review notes remain in the kit
but no longer silently cancel automatic scheduling. Older unfinished reservations
retain their saved visibility/review policy. Posting/pinning comments and thumbnail
Test & Compare remain manual Studio tasks.

Title, description and tags are sanitized and shortened **before any upload**:

- Title: at most **100 characters**.
- Description: at most **5000 UTF-8 bytes**, without splitting Amharic characters.
- Tags: at most **500 total characters**, counting commas and implicit quotes.
  The duplicate-protection source tag is included in this same budget.

Newly generated descriptions reserve room for credits/hashtags and omit the
optional romanized block first when necessary. Complete lyrics in both scripts
remain separate artifact files. Upload-time corrections are listed in the receipt
as metadata_adjusted; overlong metadata does not cause an avoidable API rejection.

## Caption Validation and Quota

SRT is checked locally before OAuth refresh, queue planning or video insertion:
UTF-8 text, a nonempty timed track, positive cue durations, ordered start times,
a file no larger than 100 MiB, and no cues substantially beyond the recorded video duration.
The upload uses the SRT's own timestamps, not YouTube's deprecated automatic sync.
The caption language is `am`, with `isDraft: false`; no extra translation track is invented.

Caption ID, language, file hash and processing status appear in the upload receipt and
Actions summary. YouTube can process an accepted track asynchronously; a known failed
or draft track stops scheduling and requires inspection under Studio > Subtitles.
Accepted `syncing` tracks can finish processing after this workflow ends.
A successful API response is not a guarantee of later processing or search ranking.

A new track normally adds **450 quota units**: 50 for the retry-safety caption lookup
and 400 for insertion. Further recovery lookups cost 50 each; completed replays with
saved track IDs make no caption calls. These costs are in addition to existing video,
thumbnail, playlist and scheduling requests. Captions help accessibility and machine-readable
lyric discovery, but do not guarantee better SEO placement.

## amlko mezmurs Playlist and End Screens

Every newly uploaded video is added to the existing **amlko mezmurs** playlist on the
authorized channel. No playlist ID or new OAuth setup is required: the uploader
finds the playlist by name (case-insensitive, ignoring surrounding whitespace).
Playlist visibility is not changed. Missing or ambiguous names stop publishing
before new video uploads or queue planning; no replacement playlist is created.

The uploader checks membership before adding a video, saves the playlist/item IDs
with the upload receipt and retries post-upload failures on the same video.
Playlist insertion is not automatically retried as a POST: after an uncertain
response, the next run first checks whether YouTube already added it. External
API consistency means exactly-once membership cannot be guaranteed in every failure.
A newly uploaded video can remain **Unlisted** if thumbnail, playlist, caption
upload or scheduling fails before the native schedule is applied. Anyone with
the link may watch it; adding it to a public playlist can expose that link.
Retry Publish Generated Videos with the original artifact to finish scheduling.
Existing completed uploads are not changed to Unlisted. A standalone local
`--visibility private` request still starts and remains Private.

A completed older upload missing playlist metadata can also be added when explicitly
replayed through Publish Generated Videos. This does not upload the video again,
change its existing visibility/schedule, or automatically process all older uploads.

**End screens are still manual.** The public YouTube Data API has no end-screen
editing endpoint; it cannot select Best for viewer or Most recent upload.
Each upload receipt records these desired elements as manual_required and includes
a Studio editor URL. The Actions summary also links directly to that video's editor.

In Studio, choose **Editor > End screen**, add two **Video** elements, choose
**Best for viewer** for one and **Most recent upload** for the other, then Save.
They can be placed in the final 5-20 seconds; YouTube requires a video at least
25 seconds long and end screens are unavailable on made-for-kids videos.
The rendered outro area is not itself a clickable YouTube end screen.
No browser-session cookies, passwords or unsupported private endpoints are used.

See [YouTube's end-screen instructions](https://support.google.com/youtube/answer/6388789?hl=en)
and the [public Data API reference](https://developers.google.com/youtube/v3/docs/).

## Retry Without Rendering

Use **Actions > Publish Generated Videos > Run workflow**, on `main`:

- `run_id`: the number in the generation run's URL.
- `message_id`: optional; one Telegram message ID, or blank for all finished songs.
- `recover_video_id`: normally blank; only for the recovery described below.

The source run must have completed on this repository's `main` and still have
its artifacts (currently kept three days). Failed generation runs can publish
their successfully rendered song artifacts this way. Older artifacts lacking
`youtube.json`, `metadata.json` and Telegram source identity must be generated
again first.

A `youtube-upload-...` receipt artifact and YouTube links appear in the Actions
summary. Private videos are not viewable by everyone who has their URL.

## Duplicate Protection

A `youtube_uploads` map on **mezmur-state** records each destination YouTube
channel + numeric Telegram channel ID + message ID, including queued slots and
their source batch IDs. State writes preserve the
song cursor and lyrics library. Both workflows serialize state writes; generation
finalizes progress *before* publishing, so upload checkpoints cannot invalidate
the generation snapshot.

- A randomized batch plan with distinct daily EAT slots is saved **before** any video-upload request.
- A queued record is changed to an uploading reservation before a new video insert.
- The accepted video ID is saved before thumbnail, playlist, caption or scheduling work.
- Completed songs with a saved caption track are skipped on replays, even when rendered again.
  Existing videos are never automatically replaced or deleted.
- Partial uploads with known IDs resume thumbnail, playlist, caption and scheduling work on the same video.
  The subtitle SHA-256 is saved before caption insertion, and its returned track ID is checkpointed.
  A retry first finds the managed track by its language/name if an insert response or checkpoint was lost.
  Caption POST requests are never automatically retried; YouTube's unique language/name constraint
  also rejects duplicates while its list results catch up. Unrelated tracks are never modified or deleted.
- An explicitly replayed older completed upload without caption metadata can add its captions using
  the original artifact's video bytes, without changing its visibility or publication schedule.
  Different subtitle bytes are rejected on unfinished uploads; regenerated video bytes cannot backfill
  an older video's captions. This does not automatically revisit all older videos.
- Retry using the **original artifact's video bytes**, not a regenerated video
  whose timing files could mismatch the existing upload.
- The reserved visibility and saved schedule stay in force on retries. Changing
  retry inputs cannot trigger an immediate publication.

Exactly-once posting across two services cannot be guaranteed if a connection
dies just as YouTube accepts a video. If the response/checkpoint is lost, the
reservation stays `uploading` and another video insert is blocked.

Check YouTube Studio and the previous receipt/log for the accepted video ID.
Run **Publish Generated Videos** with the same original `run_id`, one `message_id`
and that `recover_video_id`. Ownership and a deterministic source tag are checked
before resuming. If Studio confirms **no video was created**, an administrator
may remove only that song's incomplete reservation from `state.json` on
`mezmur-state`, then retry the original artifact. Never clear reservations
blindly: that can create duplicates.

This repository is public. State and receipt artifacts expose video/source IDs
and links, including **unlisted** links. Use private videos for access control.
OAuth tokens and resumable session URLs are never stored there. Raw SDK errors
are not printed because they can contain sensitive URLs.

## Explicit Corrected Reuploads

Ordinary retries reuse the saved video. An explicitly requested corrected reupload
uses `prepare_reupload` with the known previous video ID, a stable request ID and
the validated new artifact. The previous receipt remains archived in
`youtube_uploads`, including any future release reservation; the original YouTube
video is left in place. The new reservation uses a distinct source marker and is
bound to its video and subtitle hashes. Repeating the same request resumes that
reservation rather than creating another copy. Uncertain uploads still require
the existing recovery checks.

## Local Validation

```bash
python -m mezmur.upload --folder output/song-22 --dry-run
# With YOUTUBE_OAUTH_JSON, YOUTUBE_CHANNEL_ID, GITHUB_REPOSITORY and GH_TOKEN configured:
python -m mezmur.upload --folder output/song-22 --visibility public --thumbnail b
```

Dry run validates the kit without OAuth refresh, network requests, state writes
or uploads. Tests mock network calls and exercise the official SDK's request
construction. Live uploads require your own channel authorization and quota.

Official references: [video upload](https://developers.google.com/youtube/v3/docs/videos/insert),
[caption upload](https://developers.google.com/youtube/v3/docs/captions/insert),
[caption lookup](https://developers.google.com/youtube/v3/docs/captions/list),
[playlist lookup](https://developers.google.com/youtube/v3/docs/playlists/list),
[playlist membership](https://developers.google.com/youtube/v3/docs/playlistItems/insert),
[metadata limits](https://developers.google.com/youtube/v3/docs/videos#snippet.description),
[native scheduling](https://developers.google.com/youtube/v3/docs/videos#status.publishAt),
[OAuth Playground](https://developers.google.com/oauthplayground/),
[Desktop app OAuth](https://developers.google.com/identity/protocols/oauth2/native-app).
