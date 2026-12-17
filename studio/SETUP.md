# ViMax Studio

## For the team (nothing to install)
The studio runs on the GPU server. Join the company's Tailscale network, then open **http://100.116.96.30:4200**.

## Running it on the server (admin)
- Code: `/root/vimax/studio` (own Python in `.venv`), Claude Code: `/root/vimax/claude`, its login: `/root/vimax/claude-home`.
- It runs as the system service `vimax-studio` (file: `vimax-studio.service`): it starts by itself after a server
  reboot and comes back within 10 seconds if it stops. Restart by hand: `/root/vimax/studio/start_server.sh`.
  Status: `systemctl status vimax-studio`. Log: `/root/vimax/studio/studio.log`.
- Sign Claude in again (if the header says "not signed in"): run `server_claude_login.ps1` from the ViMax folder on a PC
  with the server key, open the link it prints, approve, paste the code back.
- Update the code: copy the changed files into `/root/vimax/studio`, then run `start_server.sh`.

---

# Older way: one-time setup on an animator's PC

After this, the animator only double-clicks `start_studio.bat` and works in the browser.

## What runs where
- **This PC:** the studio page, Claude Code (the director) and the film files (`.working_dir/studio/<film>/`).
- **GPU server:** Flux (pictures) and MiniMax H3 (clips with sound), reached through an SSH tunnel on port 8188.
- **Groq:** speech-to-text, to compare what is said in a clip with the script line.

## Steps (once per PC)
1. **Copy the `ViMax-main` folder** to the PC, including `.venv` and `configs/film_h3.local.yaml`
   (it holds the workflow settings and the speech-to-text key; do not share it outside the team).
   On a PC without the `.venv` folder: install Python 3.12 and `uv`, then run `uv sync` in the folder.
2. **SSH key for the GPU server:** put the private key at `C:\Users\<name>\.ssh\gpu_key`.
3. **Install the Claude desktop app** (it brings Claude Code with it), or install Claude Code alone.
4. **Sign Claude Code in, once.** Each animator signs in with their own Claude account (Pro, Max or Team seat):

       claude auth login

   If `claude` is not found, use the copy inside the desktop app:

       & (Get-ChildItem "$env:LOCALAPPDATA\Claude-Data\*\claude-code\*\*\claude.exe" | Sort-Object LastWriteTime | Select-Object -Last 1).FullName auth login

   A browser window opens; approve it. The studio header then shows "Director: ready".
   Instead of signing in, a company API key also works: set `ANTHROPIC_API_KEY` before starting the studio
   (then every film is billed to that key, roughly 1 to 2 dollars per short film with Opus).
5. **Start:** double-click `start_studio.bat`. It opens the tunnel, starts the studio and opens the page.

## Daily use
- **+ New film:** name, look, script, which Claude model directs. Press "Make the film".
- **Live** (right side): every step the director takes. **Stop** ends the work and cancels our job on the GPU.
- **Tell the director:** any change in plain words ("Shot 4: the apple should be green"). **Continue** carries on
  after a stop or a usage limit.
- **Each shot:** picture, clip, the line, what was heard. Move it, leave it out, trim it, or open "Prompts" to change
  the prompt by hand and remake the picture or clip without Claude.
- **Rebuild film** after changing the cut. **Download** gives the finished MP4.

## Clip quality (speed)
Chosen per film in "+ New film" (Clips), and changeable later next to "Rebuild film":
- **Fast clips, upscaled to 720p** (default): every shot is made and checked as a fast clip (864×480, about
  1 minute). Then each checked clip is enlarged to 720p by the video upscaler (Real-ESRGAN, about 20 seconds per
  clip) and the film is built at 1280×720. The upscaler only sharpens: the clip the director checked is the clip
  in the film. The director works ahead: it sends clips to the GPU two at a time and prepares the next shots while
  they render, so the GPU is never waiting for Claude.
- **Fast clips only (480p):** fast clips and a draft film. "Finish in 720p" upscales them later without the
  director; each shot also has "Upscale to 720p".
- **Full-size render (1344×768, slow):** every clip rendered full size, about 4 minutes each, as before.

## Good to know
- One job at a time: the GPU is shared with other work on the server. A full-quality clip takes about 4 minutes.
- The model can be changed for every note: Opus for directing, Sonnet or Haiku for small changes.
- If the header says "GPU server not reachable", the tunnel is down: start `start_studio.bat` again.
- The director may only run `director.py` and write inside the film's own folder.

## Bucket and CDN
With `obs.env` in the project folder (copy `obs.env.example`, fill in the Huawei OBS keys, `chmod 600 obs.env`,
restart the studio), every built film is uploaded to the bucket as
`<OBS_PREFIX>/<film name>/final_<build time>.mp4`, and every shot's clip and 720p version as
`<OBS_PREFIX>/<film name>/shots/NN/clip_<time>.mp4` and `.../final_<time>.mp4`. The page plays them from the CDN
(`CDN_URL`, https://media.zongmobiletv.com). Each rebuild gets a new name, so the CDN never shows an old cut; the
earlier build is removed from the bucket once the new one plays. Under the film the page says where it is playing
from. While the CDN does not serve the file (it refused .mp4 files on 2026-12-10), the film is played from the bucket
by a signed link (valid 6 hours, made fresh each time the film is opened), and the CDN is asked again every
2 minutes. If the upload fails, the copy on this server is played and the upload is tried again every 2 minutes. Download always gives the copy on this server. The code is in `storage.py` and
`sync_bucket` in `studio.py`; the state per film is in its `bucket.json`. Needs `boto3` in the `.venv`.

## Users
Everyone signs in with a name and a password. There are three roles: **admin** (everything, plus the Users screen),
**editor** (makes and changes films) and **viewer** (watches only). The Live log says who asked for each job.
- **Whose films:** a film is seen by the person who made it (its owner), by the accounts the owner shares it with,
  and by admins. Sharing is under "Owner and sharing" on the film (right column): the owner or an admin types the
  account names; an admin can also change the owner. An editor a film is shared with can change it; a viewer can
  only watch, so a viewer sees nothing until a film is shared with them. Films made before accounts existed have
  no owner and are seen by admins only, until an admin gives them one. It is kept in the film's `access.json`.
  While the GPU works on someone else's film, others only see that the studio is busy.
- An admin adds people under **Users** in the header (name, password, role), changes a role, sets a new password or
  removes an account. A removed account, or one given a new password, is signed out at once.
- Everyone can change their own password under **Password**.
- After 5 wrong passwords a name (and the computer trying) waits 10 minutes.
- First admin, or a lost admin password, from the server's shell in the project folder:
  `.venv/bin/python accounts.py add NAME admin` or `.venv/bin/python accounts.py password NAME` (prints a new
  password; no restart needed). `accounts.py list` shows the accounts.
- The accounts are in `users.json` (passwords only as scrypt hashes) and the sign-ins in `sessions.json`, both
  private files in the project folder. A sign-in lasts 30 days.
- The studio is still reached only over Tailscale, which also encrypts it. It speaks plain http, so do not put it on
  the open internet without an https proxy in front.
