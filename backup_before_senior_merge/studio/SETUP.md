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
