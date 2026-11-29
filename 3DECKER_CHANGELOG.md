# 3DECKER — iw3

## What's New

This is the changelog for **3DECKER**, this project's own name for its heavily
customized build of iw3 (the 2D-to-3D video converter). Everything below was built
or fixed on top of the original, free iw3/nunif tool. It's written in plain
language, grouped by what each thing actually does for you — not as a technical log.

For what every individual setting does, hover over it in the app — every control has
its own detailed tooltip. This file is the bigger picture: what's changed and why
it matters.

---

## Latest Update — November 28, 2026

**Added to the 3DECKER window (Advanced level, right after Depth Edge Snap):**
- **Scene Safety Check** with **Max 3D Strength Cut** and **Max Convergence Raise**: checks every scene at its cut and only steps in for risky ones (deep detailed backgrounds, lots of movement, shaky depth, extreme pop-out, objects cut off at the frame edge). Off by default.
- **Auto Convergence per Scene** with **Mode** and **Share in Front**: instead of one Convergence per shot type, every scene gets its own, decided at the cut and held for the whole scene. "front" puts the same share of the picture in front of the screen every scene; "subject" places the main character at the screen with the background behind, like real 3D films. Off by default; not yet tested on a full movie.

**Fixed: a finished conversion could lose its finishing steps if another program was reading the file at the last second.** At the very end, 3DECKER renames the finished file; if something else had it open at that moment (a Shield preview copy, an antivirus scan, a player), the rename gave up after 8 seconds and the movie was left without its Dolby Vision, 3D tag and restored audio/subtitles (this happened to a 7-hour Mario run). It now waits up to 10 minutes for the file to be released and says so in the log.

**Good to know:** the checks that judge a scene *before* the 3D is made could not catch every bad scene (for example Mario's 16:49 workshop with depth reset). A "measure, then fix" step that checks the real finished 3D is being built for that.

## Update — November 27, 2026

**Added: "Scene Safety Check" (off by default, command line for now: `--scene-safety`).** It looks at each scene once, at the cut, and only steps in for risky ones: scenes with a deep background full of detail (where the two eyes disagree most, like the rubble in Mario's ruins at 8:12) get up to 10% less 3D strength, and scenes where something pops out very far or is cut off by the frame edge get a slightly higher Convergence. The change is held for the whole scene and every changed scene is listed in the job log. In the Mario test it changed 34 of 276 scenes and made the ruins about 4% cleaner; overall the effect is small by design.

**Good to know (tests, no setting changed):** Foreground Scale with matched Convergence (Wides 0.25, Mid 0.5, Close-Ups 0.75) made the 3D about 9% cleaner around moving characters and 14% less smeary, with slightly shallower backgrounds. Edge Snap and Smear Guard each help a little, and turning either off made things slightly worse.

## Update — November 26, 2026

**Added: "3DECKER Preview": watch a conversion halfway, in your own player.** While a video is still being converted it has no time length yet, so players can't show the length or jump around. Right-click the file being made → **Send to → 3DECKER Preview** (or drag it onto the **3DECKER Preview** icon on your desktop). A few seconds later a playable copy, with its length so far and working seeking, opens in your normal player (VLC, MPC-HC...). The copy goes into a "previews" folder next to the file; the conversion itself is not touched.

**Added: "3DECKER Auto Preview": previews made for you, ready for the NVIDIA Shield.** Runs quietly in the background (starts with Windows). Every 5 minutes, for every movie being converted, it refreshes a playable copy in a "previews" folder next to it, named with how far it goes (for example `..._PREVIEW_upto_0h47m.mkv`), so on the Shield you just open the one with the biggest number. A preview you are watching is never replaced; older ones are cleaned up, and all previews of a movie are deleted when its conversion finishes.

## Update — November 25, 2026

**Added: depth curves can reuse depth that was already calculated.** Building a Depth Curve Match curve normally runs both depth models over the movie again, which takes hours for a whole movie. It can now reuse the depth saved from an earlier calibration, after checking it was made with the same settings (model, reset look, resolution, EMA and time range). Building a new curve "mix" from saved depth takes minutes instead of hours. For now this is a command-line option (`--source-depth-from` / `--target-depth-from`), not in the Calibrate window.

**Good to know (tests, no setting changed):**
- **The occasional depth "snap" with VDA_L** (for example the shell at 6:33 in Mario) also happens in the original January 2026 iw3. It's how VDA_L works, not something an update broke. Any_V3 doesn't have it.
- **The "my curve + reset" depth curve made moving characters look a little off.** At the same amount of pop, the Mario curve was about 18% cleaner on moving characters. Smear Guard and Edge Snap were not the cause.

## Update — November 24, 2026

**Added: "Depth Edge Snap" (off by default).** Right before the 3D is built, it lines the depth map's edges up with the objects' outlines in the picture, so the background next to a character isn't dragged along and wobbling (the "jello" look around edges). In the Mario test at 1.0 the two eyes matched better in 7 of 8 scenes (cage 16% cleaner, also Peach, Yoshi and the stars) with the same pop-out, and nothing got worse. Try 0.5–1.0.

**Note:** Smear Guard makes that edge "jello" more visible in some scenes, because it softens the depth at edges. Use it when thin objects smear, not as an everyday setting.

## Update — November 23, 2026

**Added (experimental, off by default): "Depth Jump Glide".** Tries to turn VDA_L's occasional sudden depth snaps (when it re-estimates an object at one of its internal 32-frame handovers) into a short glide. In testing it could not tell those snaps apart from normal depth changes well enough: strong enough to fix the snap, it delayed depth in other scenes; gentle enough to be harmless, it missed the snap. It is kept only for experiments; leave it at 0. For a scene with a visible shift, Any_V3_Metric_Large doesn't have this problem.

**Improved: two small fixes from the original iw3 author (nagadomi).** Model files now load in "safe mode" by default, which blocks hidden code inside a downloaded model file (all waifu2x and iw3 models checked and still load), and images with broken gamma values are now handled safely. A third update was deliberately skipped, because it would have uninstalled packages 3DECKER still uses for the waifu2x web server and the iw3 player.

**Added: "Edge Steady" (off by default).** Holds object outlines steady over time, but only at the spots that actually wobble back and forth between frames, like a soft edge the depth AI redraws slightly differently each frame while the camera moves. It follows the camera and object motion, so it doesn't lag the way Object Stability can, and it leaves steady edges, real depth changes and everything else untouched. Each conversion with it on writes an **Edge Steady log** listing where it acted. Try 0.5–0.75 with Limit 1.0.

**Added: "Smear Guard" (off by default).** Before the second eye is drawn, it finds the spots where the depth jumps so sharply that the picture would be stretched (the smearing around cage bars, spears, or an object entering at the edge of the frame) and eases the depth only there. The rest of the picture keeps its full depth and pop. The effect is smoothed over time, so a guarded edge doesn't flicker while the camera moves. Try 0.5 with Smear Guard Limit 12; lower the limit to catch more edges. Each conversion with Smear Guard on also writes a **Smear Guard log** next to the output, listing per scene how often it stepped in, how much of the picture it touched and the biggest depth jump it found, plus the scenes where it worked hardest. It fills in while the conversion runs (updated about every 30 seconds) and is finalized at the end.

**Fixed: Shot Lock thresholds sometimes missed scenes that sit exactly on the threshold value.** A scene measured at exactly your Low threshold (for example 3.8) could be counted as Mid instead of Wide, because the computer stores 3.8 as 3.8000000000000003. Now a scene exactly on a threshold always counts the way the label says, for Convergence, Foreground Scale and Edge Fix Shot Lock. Found in the 5-group Mario test, where every 3.8 scene had landed in Mid.

## Update — November 22, 2026

**Added: "Midground Roundness" (off by default).** A depth-curve reshape like Foreground Scale, but centered on the middle distance: subjects at mid distance get more depth inside themselves (rounder faces and bodies), while the far background gets flatter and the nearest things pop out a little less. The nearest and farthest points stay where they are, and nothing overlaps, since depth is moved, not pixels. Set one amount for all scenes, or (with Convergence Shot Lock) a separate amount per shot type: Wide, Mid, Close-Up, and the new Extreme Wide / Extreme Close-Up. "Roundness Center" moves where the roundness is concentrated. Try Mid 0.4–0.5 to start. With the Foreground Scale debug overlay on, the value shows on the video as "Rnd".

**Added: "5 Shot Groups" for Pre-Plan Every Scene (off by default).** Besides Wide, Mid and Close-Up, scenes beyond your High and Low thresholds can now become **Extreme Wide** and **Extreme Close-Up**, each with its own 3D Strength, Convergence and Foreground Scale. Use it to push big scenery further behind the screen, or to calm the very tightest close-ups (e.g. Foreground Scale 0.5–0.75 for Extreme Close-Up only) without touching your other shots. Set the two extra thresholds one step beyond High / Low (e.g. 4.1 and 3.6). The labels follow your Invert setting automatically, and empty boxes simply reuse the neighbouring group's value. The scene plan and logs show the new group names. Foreground Scale for the extra groups needs "Follow Convergence's Shot Decision" on.

**Added: "Target: apply this curve first" in the Calibrate Depth Curve window (off by default).** Use it with "Target: Reset Look" to build one curve that equals **your current curve plus the reset look**. Set "Borrow Curve From" to your own model (e.g. VDA_L), tick both options, and leave the file box on your current curve (it fills in automatically). Save under a new name. Use the result in normal conversions as your Depth Curve file. In the Mario test it brought characters out of the screen in shots where they used to sit behind it (Yoshi and Luigi went from 0 to about −25 px), gave close-ups and mid shots the most pop of any curve, kept wide shots' depth, and kept the cage and spears clean.

**Added: "Target: Reset Look" in the Calibrate Depth Curve window (off by default).** With it ticked, the calibration learns how to turn your normal depth into the "reset look": the extra separation you get when every scene uses its own full near-to-far depth range. You then use the saved curve in normal conversions with Depth Curve Match, with no reset happening, so thin objects like cage bars and spears don't smear the way the real reset made them. Pick "Borrow Curve From: Any_V3_Metric_Large" to get Any_V3's look and the reset look in one curve, or pick your own model (now at the bottom of the list) for only the reset look. Save it under a new name so you keep your current curve. In the Mario test it gave close-ups and mid shots about 10 px more pop-out than the normal curve while keeping the cage clean. It's a little milder than the real reset, because one curve gives the average effect, not each scene's own.

**Improved: five fixes from the original iw3 author (nagadomi).** A fix for how frames are handed to the NVIDIA video encoder (NVENC) on the graphics-card path, a faster color conversion before encoding, no sudden graphics-memory jump when a scene's frames are flushed, a `--compile` fix for the 3D model in one processing path, and a frame-offload fix for Video Depth Anything when Flicker Reduction is off. Tested on a real Mario clip: the picture is the same as before (only tiny encoder rounding differences), with slightly lower average graphics-memory use.

## Update — November 21, 2026

**Improved: ticking or unticking Auto 3D Strength's "Invert" now swaps your Shot Lock values for you.** Shot Lock's Wide and Close-Up boxes really mean "high 3D Strength" and "low 3D Strength", and Invert flips which real shots get the high strength. So turning Invert off used to mean swapping your numbers by hand. Now, when you click Invert, the Wide and Close-Up boxes of Convergence, Foreground Scale and Edge Fix Shot Lock swap automatically, so every real shot keeps the value you gave it. The box labels show which real shot each box is for, for example "High Strength Value (Close-Up)".

**Fixed: scene logs and the scene plan now name the real shot type.** With Invert off, real close-ups used to be tagged [Wide] and wide shots [Close-Up]. Every log (Convergence, Foreground Scale, Edge Fix, Combined) and the scene plan now say Wide, Mid or Close-Up for what the shot really is.

**Added: "Show Foreground Scale on Video (debug)" (off by default).** Like the 3D Strength and Convergence debug overlays, it writes the Foreground Scale used for each frame into the bottom-left corner, for example "FG 0.25". All three can be on together without overlapping. The numbers are burned into the picture, so use it for test clips only.

**Added: "Pre-Plan 3D Strength: Wide / Mid / Close-Up", three boxes under Pre-Plan Every Scene (empty = off).** Pre-Plan still works out each scene's shot type the normal way. These boxes then give every scene of that type exactly the 3D Strength you type, for example Wide 3.7, Mid 3.8, Close-Up 3.9. Keep your Auto Range wide (3.6–4.2) so the shot types are told apart well. Squeezing the Auto Range to 3.7–3.9 made almost every scene "Mid". The boxes always mean the real shot, whether Invert is on or off.

**Changed: the debug numbers on the video now sit together in one block in the top-left corner:** "3D 4.1", then "Conv 0.00", then "FG 0.25", one under the other. If one of the three is turned off, the ones below it move up, so there's never a gap.

**Fixed: Pre-Plan measured scenes slightly wrong in clips that use a Start Time.** A clip always starts decoding a little before the Start Time (at the nearest keyframe, often about 1 second early), and the pre-scan didn't account for that. So in clips, each scene's 3D Strength was partly measured from the end of the shot before it, and a scene could land on a different shot type than in the full movie. The pre-scan now uses each frame's real time, so test clips plan every scene exactly as a full-movie conversion does. Full-movie conversions were not affected.

**Fixed: the Pre-Plan scene plan file was saved outside your output folder** (as "<folder name>_scene_plan.txt" next to the folder) when the output box was a folder. It's now saved inside the folder, next to the movie, like all the other scene logs.

## Update — November 20, 2026

**Added: "Pre-Plan Every Scene (decide before rendering)", a checkbox next to Group Short Scenes (off by default).** Before, when the movie cut from a wide shot to a close-up (or back), the new shot started with the old shot's depth and convergence, and you could see them shift during the first moments of the new shot. With this box ticked, before rendering starts, 3DECKER works out every scene of the movie in advance: its 3D Strength (measured over the whole scene), whether it's Wide, Mid or Close-Up, its Convergence Plane value and its Foreground Scale value. During rendering, every scene starts on its own values from its very first frame, so each change happens exactly at the cut, where it's hidden. Minimum Scene Length and Group Short Scenes are built into the plan. The scene-cut scan is done once per movie and saved, and the shot-framing pre-scan is saved too, so converting the same movie again skips it. The plan is written next to your output as `..._scene_plan.txt`, so you can see every scene's values. It needs Auto 3D Strength on, and it adds a pre-scan of a few minutes the first time a movie is converted.

**Fixed: Minimum Scene Length and Group Short Scenes could get scene lengths wrong when converting only part of a movie** whose full scene scan had already been saved. Only the cuts inside the part being converted are used now.

**Improved: Depth Curve Match's Calibrate window can now use clips from several different movies to build one curve.** In the "Sample Clips" box, a line like `00:10:00-00:11:30` still takes the clip from the main movie, and you can now also add a line from another movie by putting its file first, then a `|`, for example: `E:\Movies\Other Movie.mkv | 00:10:00-00:11:30`. All clips are pooled into one curve. That lets you build a small set of **reusable curves**, such as one for live-action movies, one for CGI animation, one for classic hand-drawn cartoons and one for mixed live-action + cartoon films, each learned from several movies of that kind, instead of making a new curve for every movie. The window checks that every movie file you list actually exists before it starts.

**Added: "Group Short Scenes (average)", a checkbox next to Minimum Scene Length (off by default).** With Minimum Scene Length on, a run of quick shots used to keep the depth of the last *long* shot before them. In Mario, a 34-second wide shot's deep settings carried into the 3-second cage shot. With this box ticked, whenever 2 or more short shots come one after another, they're treated as a group. A quick pre-scan before the conversion works out each shot's 3D Strength, and the group gets the **average** of its own shots, applied from the group's first shot until its end, with one smooth change instead of one per cut. A single short shot on its own still keeps the previous shot's settings. It needs Auto 3D Strength with "Use Real Scene Cuts" on, and adds a short pre-scan at the start of each conversion. The job log says how long it took and how many groups it found.

## Update — November 19, 2026

**Added: "Minimum Scene Length to Switch" for Convergence Plane's Shot Lock (off by default; choose 1.0–5.0 seconds).** Scenes shorter than the length you pick keep the previous scene's depth settings instead of switching. That means no new Wide/Mid/Close-Up decision and no glide for a quick shot. Foreground Scale keeps its settings too when it follows Convergence, and with "Use Real Scene Cuts" on, Auto 3D Strength also keeps its value through those short shots. Long scenes switch exactly as before, with no added delay: 3DECKER already knows every scene's length from its scene scan before the conversion starts. Why: reacting to every quick cut reshapes the depth about twice as often (a real Mario comparison found 339 changes vs 162 in 49 minutes), and every reshape is a moment where thin objects and edges can show artifacts. Try 2.0–2.5 for a calmer feel, or 3.5 if quick wide shots like the Mario cage still show artifacts.

**Added: two Auto 3D Strength options that help Shot Lock decide on the right number, "Use Real Scene Cuts" and "Apply Settled Value" (both off by default).**
- **Use Real Scene Cuts:** with Scene Detection off, Auto 3D Strength used its own quick guess to spot scene changes, comparing each frame with the one before. Convergence's Shot Lock uses a separate, more thorough scene scan. When the quick guess noticed a cut late, Shot Lock decided using the *previous* scene's strength. With this on, Auto 3D Strength changes on exactly the same cuts Convergence uses, so all three features (3D Strength, Convergence, Foreground Scale) switch scenes on the same frame. It doesn't turn on Scene Detection.
- **Apply Settled Value:** after a cut, Auto 3D Strength looks at the first dozen frames to work out the scene's real strength. Until now it actually kept its first-frame guess, because its "only change if the difference is big enough" rule was wider than a typical Auto Range like 3.6–4.2. With this on, it smoothly moves to that better, averaged value about half a second after the cut.

**Added: "Late Correction (re-check once settled)" for Convergence Plane's Shot Lock (off by default).** Shot Lock decides Wide/Mid/Close-Up once, near the start of each scene, but Auto 3D Strength can still be climbing at that moment. In a real Mario conversion, a 67-second scene was decided as "Mid" at about 3.94 and stayed Mid the whole time, even though it settled at 4.003, which counts as Wide with your 4.0 threshold. With Late Correction on, once Auto 3D Strength has settled, the scene is checked again. If the settled value belongs to a different shot type, the scene is corrected once and moves there smoothly with your Switch Style, such as glide. Foreground Scale follows the correction too if "Follow Convergence's Shot Decision" is on. It needs 12 settled frames in a row to agree before acting and corrects at most once per scene, so it never flips back and forth.

**Added: Foreground Scale's Shot Lock can now follow Convergence Plane's Shot Lock decision, via a new "Follow Convergence's Shot Decision" checkbox (off by default).** The two Shot Lock features used to decide Wide/Mid/Close-Up separately and at different moments: Foreground Scale instantly, Convergence after its settle and wait time. So they could disagree about the same scene. In a real Mario conversion they disagreed in 14% of scenes, for example Convergence choosing "Mid" while Foreground Scale chose "Close-Up". That mixes two depth shapes neither of your presets was designed for, which can make a scene look odd. With the box ticked, Foreground Scale always uses the same shot type Convergence chose. Its own Wide/Mid/Close-Up values are still used; only its own threshold boxes are skipped. It only works when Convergence Plane is also in shot_lock mode.

**Added: a "glide" Switch Style for Foreground Scale's Shot Lock, with its own "Glide Duration (frames)" box (default 30).** This is the same smooth, camera-move-like transition Convergence Plane got yesterday: it starts gently, speeds up, and lands exactly on the new value after the set number of frames, with no sharp first step and no lingering creep. For the smoothest result, set both Convergence Plane and Foreground Scale to "glide" with the same duration, so they move together.

**Improved: Depth Curve Match no longer over-deepens distant backgrounds, using a new "Max Stretch" setting in the Calibrate window (default 1.5).** In real testing on Mario, the calibrated curve stretched the farthest part of each scene about 2.2×. On wide shots full of distant scenery, that pushed the background very far back and turned small ripples into patchy, layered-looking depth. Max Stretch caps how much any part of the depth can be stretched. The depth it saves is shared out to the middle distance and near subjects, so the overall pop stays the same, just spread more evenly. It also removes a sudden jump at the very farthest point of the depth that every curve had before. You don't need to redo a long calibration: an existing curve can be reshaped with the new limit in a second and saved as a separate file, which you then choose with the "Curve File" box.

**Fixed: the 3DECKER window could keep a large chunk of graphics memory (about 10GB in a real case) while RIFE was running, when "Hybrid Frame Rate" was on.** The app already handed back its graphics memory before starting RIFE, but Hybrid Frame Rate's motion scan runs on the graphics card right after that, and nothing tidied up again before RIFE started. On a full card, the overflow spills into much slower system memory, so RIFE can take far longer than it should. It now tidies up again right before RIFE starts. Your job log also gets one new line at that moment showing exactly how much graphics memory the app was still holding, so if anything is still left over it shows up plainly instead of being guessed at. Nothing to turn on.

**Tip, from the same investigation: "RIFE Motion Detail" (on the Processor tab) at 2.0 uses several times more graphics memory than 1.0 on 4K files.** It's a separate setting from the standalone RIFE tool's own Motion Detail, so the two can differ without you noticing. That's why in-conversion RIFE can use far more memory than standalone RIFE. Keep it at 1.0 unless a movie actually shows blur or ghosting on fast motion.

## Update — November 18, 2026

**Added: a "Curve File" box in Depth Curve Match, so you can choose which saved calibration a job actually uses.** Previously the setting always silently loaded the one fixed file every "Calibrate..." run would overwrite — there was no way to point a job at a different saved curve, even though the Calibrate dialog already let you save different attempts under different names for comparison. Now there's a text box with a "Browse..." button right above the status line: leave it blank to keep using the default file (exactly like before), or pick any other saved curve .json file to use that one instead. The status line, the pre-start warning, and the job log all follow whichever file you pick.

**Fixed: both Convergence Plane's "shot_lock" mode and Foreground Scale's own separate Shot Lock mode (Classify By set to divergence) now treat your High Strength Threshold as inclusive ("4.0 or higher"), not "strictly above 4.0."** A scene that scanned at exactly your typed-in threshold number was landing on Mid instead of Wide/High — now that exact number itself always counts as Wide/High, matching what the box's own name implies. This isn't tied to the number 4.0 specifically — whatever number you type into the box becomes the exact inclusive cutoff. The Low threshold was already inclusive and is unchanged.

**Added: a new "Wait for Auto 3D Strength to Settle" option for Convergence Plane's "shot_lock" mode, off by default.** Auto 3D Strength doesn't always reach its real, final number for a scene right away — it can keep climbing for a bit after a cut. Convergence's shot_lock normally makes its one Wide/Mid/Close-Up decision for a scene quickly and locks it in, which could occasionally mean deciding on a number that hadn't finished climbing yet (this is what caused a real case where Convergence said "Mid" and Foreground Scale said "Wide" for the exact same scene's real strength). Turn this new option on and shot_lock will wait for Auto 3D Strength to confirm it's truly done settling before locking in its decision — with a "Max Extra Wait (frames)" cap you can adjust, so it can never wait forever. Off by default; nothing changes unless you turn it on.

**Added: a new "glide" Switch Style for Convergence Plane's "shot_lock" mode, fixing a real trade-off in the existing "ease" option.** "ease" glides smoothly toward a new scene's value, but its very first visible step is always its biggest — which can still read as a small snap right when a cut happens, especially when Wide and Close-Up are set far apart. Raising Convergence Smoothing to soften that first step only ever trades the problem: it then lingers, visibly still adjusting, for even longer afterward. The new "glide" option fixes both at once with a different motion shape (like a smooth camera move): it starts gently, picks up speed in the middle, then eases to a stop exactly when it lands on the new value — no sharp first step, and no lingering afterward. It has its own new "Glide Duration (frames)" field, completely separate from Convergence Smoothing. "ease" is unchanged and stays available if you prefer it.

## Update — November 17, 2026

**Added: "Depth Curve Match" — a new, Expert-only option that lets a flatter-looking depth model borrow the "big pop" look of a punchier one, without the cost of running both models on every job.** If you switch your Depth Model to something more stable frame-to-frame (like VDA_L) but miss the bigger near/far separation another model (like Any_V3_Metric_Large) used to give you, this reshapes the new model's depth so its overall "spread" resembles the other one's — not just stretching the same numbers like the Foreground/Midground/Background Pop sliders already do, but genuinely borrowing the other model's distinctive look. You set it up once with a new "Calibrate..." button, which runs a short minute-or-two sample clip (not your whole movie) through both models one time and saves the result — every job after that just loads the saved result automatically, with nothing to look up or type in by hand. Off by default, zero cost unless you calibrate and turn it on.

**Improved: the "Calibrate..." tool now lets you sample several different moments from your movie instead of just one.** The first version only took one time range, which meant the saved curve was shaped by whatever single scene you picked — great for scenes similar to it, less so for very different ones elsewhere in the movie. The Calibrate window's Start/End Time boxes are now one "Sample Clips" box where you can list several short moments (a wide shot, a close-up, a flatter scene, etc.), one per line — the tool pools all of them together into one, more generally-useful curve. You can also now save each calibration to its own file name, so you can try a few different approaches and compare them instead of one always overwriting the last.

**Fixed: the Calibrate tool now matches your real Object Stability/Depth Detail Refinement/EMA Normalize/Depth Anti-aliasing settings instead of always running with all of them off.** Those settings genuinely change what a depth model outputs, so leaving them off during calibration meant the saved curve could be measuring a slightly different version of your model than what your real jobs actually produce. The Calibrate window now shows a line confirming exactly which of your current settings it's matching (or says plainly when none are on). Good news confirmed while fixing this: Auto 3D Strength, Convergence, and every Pop/Divergence setting genuinely never affected calibration at all — those only matter later, during the actual 3D render — so there was nothing to fix for those.

**Fixed: the Calibrate tool now also matches your real Depth Resolution/"Limit to source" setting.** It previously always ran at full native resolution no matter what resolution you actually use for real jobs — now it uses the same one, and refuses with a clear message if that field somehow holds an invalid value before it even opens the Calibrate window.

**Fixed: Depth Curve Match now actually tells you whether it's working.** Turning its Strength up on doesn't by itself prove a calibrated curve was found and used — if the saved curve file ever went missing or got moved, a job would previously run with zero effect from this setting and zero sign anywhere that anything was wrong. Now: every job's log names the exact curve that was used (which models, how many frames, when it was calibrated), or says plainly that none was found — and if you click Start with Strength turned on but no valid curve on hand, you'll get a pop-up warning before the job even begins, so you're never guessing after the fact.

## Update — November 16, 2026

**Added: Object Stability's "Speed" dropdown now has a 4th option, "AI (RAFT) + Occlusion Check."** After real testing showed plain "AI (RAFT)" could still show random, localized glitches on certain tricky movements (something passing behind something else, fast or unpredictable motion), this new option has the AI tracker double-check its own work every frame — it tracks motion both forward and backward and compares the two, and pulls back smoothing specifically wherever they disagree, instead of guessing blindly. Costs more GPU time than plain "AI (RAFT)" since the tracker now runs twice per frame instead of once. "Accurate" stays the default — nothing changes unless you pick a new option yourself. Not yet confirmed on real footage whether this fixes the specific glitches you may have seen.

**Fixed: Object Stability's "AI (RAFT)" option (added November 14) could crash a job partway through with "Inference tensors do not track version counter."** This only affected the "AI (RAFT)" choices, not "Accurate" or "Fast" — it happened because of how/when the AI motion tracker loaded itself the first time it was needed during a job. It's fixed now and passes all existing automated checks, but hasn't yet been confirmed on a full real conversion — if you still see this exact crash, please report it back.

## Update — November 14, 2026

**Fixed: a small leftover piece of Auto 3D Strength's memory wasn't being freed along with everything else by "Free GPU memory while paused/idle."** That checkbox already moved your depth/3D models off the graphics card when a job paused or finished — but Auto 3D Strength's own small shot-framing model (used to judge how close-up or wide a scene is) was being left behind every time, a little under 200MB that only came back once you closed the app completely. It's now included in the same cleanup, every time, with no setting to turn on — if you already have "Free GPU memory while paused/idle" checked, you'll just see slightly more memory come back.

**Added: Object Stability's "Speed" dropdown now has a third option, "AI (RAFT)."** Object Stability reduces flicker in Any_V3's depth by tracking how things actually move between frames and using that to smooth the result — the existing "Accurate"/"Fast" options both track motion with a basic, CPU-only method, which is part of why it can lag or smear behind fast-moving objects. "AI (RAFT)" swaps that motion-tracking step for a real pretrained AI model instead, which reads motion more accurately, especially on fast or complicated movement — everything else about how Object Stability works (Max Shift, Flat-Area Boost, Edge Protection) stays exactly the same either way. It costs a bit more GPU time and memory per frame, and downloads a small one-time file (about 20MB) the first time you use it. "Accurate" stays the default — nothing changes unless you pick the new option yourself.

## Update — November 10, 2026

**Changed: the background autosave now runs every 15 minutes instead of every 90 seconds.** This is the quiet safety-net save that keeps your settings from being lost if the app crashes or gets force-closed mid-job — it was never a button you click, just a timer running in the background. Saving briefly freezes the whole window for a couple of seconds while it writes, so a shorter interval means that freeze happens more often. 15 minutes still protects you against losing everything since your last clean close, just with the freeze happening a lot less frequently.

**Added: Combine Scene Logs now also shows a table of how many scenes used each 3D Strength value.** Right under the 3 "average" lines at the bottom of the combined log file, you'll now see a breakdown like "3.6 -- 23 scenes, 3.8 -- 12 scenes, ..." -- most-used value first -- so you can see at a glance how a movie's 3D Strength actually spread out, without counting it yourself scene by scene. Only appears when Auto 3D Strength has data to show.

## Update — November 9, 2026

**Added: Edge Fix can now automatically get sharper/softer per shot type (Wide/Mid/Close-up), matching whatever Auto 3D Strength already decided for that scene, instead of being one fixed number for the whole movie.** Edge Fix's own tooltip has always said it should roughly track 3D Strength (Divergence) -- "~2.0-2.25 pairs with 2/1, ~3.0-3.5 pairs with 3/2" -- but until now you had to remember to go change it by hand every time 3D Strength changed. New "Edge Fix Mode" dropdown next to Edge Fix: leave it on "Constant" (default, unchanged) or switch it to "Shot Lock" and set your own Wide/Mid/Close-Up X/Y value pairs plus your own High/Low strength thresholds -- same idea as the Shot Lock already available for Convergence Plane and Foreground Scale, just for Edge Fix. One real difference: this one is "snap only" -- it jumps straight to the new pair at a scene change rather than easing into it, because Edge Fix's numbers are whole-number counts that can't glide smoothly the way Convergence Plane's and Foreground Scale's numbers can. Only means something with Auto 3D Strength actually turned on.

**Added: Combine Scene Logs now also shows which Edge Fix value (Wide/Mid/Close-up) was used in each scene, right alongside 3D Strength, Convergence, and Foreground Scale.** The "Combine all scene logs into one file" checkbox (now covering 4 features instead of 3) adds an Edge Fix column to every scene's line in the merged file, tagged with which locked value it used whenever Edge Fix Mode is set to Shot Lock. There's also a new standalone "Log Edge Fix Value per Scene" checkbox for anyone who wants just that one log without turning on Combine Scene Logs -- works the same way the existing Foreground Scale/Convergence/3D Strength per-scene logs already do, including writing live as the movie converts.

**Added: a new "Experience Level" setting (Basic / Advanced / Expert) that controls how many settings you see at once, replacing the old "Show Advanced Settings" checkbox.** Basic now shows just the everyday settings -- 3D Strength, Convergence, Method, Depth Model/Resolution, Stereo Format, Sharpen, Video Encoding/Filter basics, and the Processor tab -- so a new install starts with a short, focused list instead of everything at once. Advanced adds the fine-tuning features: Auto 3D Strength, the Shot Lock clusters for Convergence/Edge Fix/Foreground Scale, Depth Detail Refinement, in-pipeline RIFE, the Video Decoding tab, and the whole Standalone Tools tab (Quick Convert stays visible at every level, since it's just a shortcut, not a tool). Expert shows everything, with nothing hidden -- Pop-Out Limit/Boost, Protect Faces, Depth Pop, Dual-Pass Depth Blend, Object Stability, and every other deep setting. Hiding a setting never resets or loses its value -- if you already had something set under the old "Show Advanced Settings" checkbox, it's carried forward automatically (previously checked becomes Advanced, previously unchecked becomes Basic), and any value a hidden box is holding still gets used exactly the same when you click Start.

**Changed (same day, decker's request): Sharpen moved from Advanced to Basic tier** -- it now shows up right away instead of needing to switch tiers to find it.

## Update — November 8, 2026

**Added: a "Combine all 3 scene logs into one file" checkbox, so you don't have to open 3 separate files to compare 3D Strength, Convergence, and Foreground Scale.** Normally, turning on all 3 scene-log checkboxes ("Log 3D Strength per Scene," "Log Convergence Value per Scene," "Log Foreground Scale Value per Scene") gives you 3 separate text files. Check this new box instead and you get ONE file, with all 3 numbers on every scene's line -- and it automatically turns logging on for all 3 of those features for you, even if their own checkboxes are left unchecked. While this box is checked, you get the one combined file *instead of* the 3 separate ones, not an extra 4th file. Just like the other scene logs, it writes live, scene by scene, as the movie converts (clearly marked "IN PROGRESS" until it finishes) -- so cancelling or a crash partway through still leaves a real, readable record of every scene that finished. Needs "Auto 3D Strength" turned on too, or there's no 3D Strength number to show.

**Fixed: Foreground Scale Shot Lock's own Wide/Mid/Close-up/threshold numbers could go missing from the output filename on a long movie title with a lot of other settings turned on.** They were still showing up correctly inside the file's own embedded settings info the whole time -- just not in the visible filename, because of how the filename gets safely shortened when it would otherwise be too long for Windows to handle. Now it's positioned so it reliably survives that shortening. One small tradeoff: on an extremely long combination, Convergence Plane's own shot_lock numbers are now very slightly more likely to be the one shortened away instead, since only one of the two can go first.

## Update — November 7, 2026

**Added: Foreground Scale now has its own "shot_lock" mode, completely separate from Convergence Plane's.** You already know Convergence Plane's shot_lock -- pick a Wide value and a Close-Up value, and every scene automatically uses whichever one fits, based on the real 3D Strength number that scene is using. Now the same idea works for Foreground Scale (the setting that controls how your depth translates into pop) -- turn on "Foreground Scale Mode: shot_lock" and set your own Wide/Close-Up (and optionally Mid) values plus your own High/Low strength thresholds. These are entirely separate boxes from Convergence Plane's own shot_lock settings, by design -- you can run both at the same time, each tuned to its own numbers, both watching the same 3D Strength value and reacting independently.

**Added: Foreground Scale Shot Lock can now glide smoothly into a new value at a scene change instead of snapping instantly.** New "Switch Style" setting next to Foreground Scale's shot_lock options -- leave it on "snap" (default, unchanged: an instant jump the moment a scene locks in a different value) or turn it to "ease" and it glides there smoothly instead, with a new "Smoothing" box controlling how slow/gentle the glide is. Same idea as Convergence Plane's own shot_lock "ease" switch, but completely independent -- its own setting, its own speed, never shared with Convergence Plane's.

**Added: you can now turn on a log file for Foreground Scale too, just like the one Convergence Plane already has.** New "Log Foreground Scale Value per Scene" checkbox writes a text file next to your finished video listing the Foreground Scale value actually used for every scene, plus one overall average for the whole movie -- the same idea as Convergence Plane's own "Log Convergence Value per Scene," but for this separate setting, in its own separate file, so both logs can be turned on at the same time without interfering with each other. Works whether Foreground Scale Mode is set to Constant (every scene logs the same single value) or Shot Lock (each scene also gets tagged Wide/Mid/Close-Up, showing which value it actually locked in).

**Fixed: a real error (like running out of GPU memory) could show a confusing, unrelated message instead of the real one.** If something went wrong on the very first frame of a conversion using the Video Depth Anything depth models (VDA_L/VDA_B/VDA_Metric_*), the app's own cleanup code could crash too and paper over the real error with `'VideoDepthAnythingOnline' object has no attribute 'overlap_input'` -- which told you nothing useful. Now that cleanup can't fail that way, so if something does go wrong, you'll see the real reason (e.g. an actual out-of-memory message) instead.

## Update — November 6, 2026

**Added: shot_lock's Convergence Plane can now follow the real 3D Strength number instead of the shot's visual framing.** New "Classify By" option, set it to "divergence" instead of the default "clip" and shot_lock stops looking at the picture entirely — it watches whatever 3D Strength (Auto 3D Strength) value is actually being used for each scene instead. Set a "Strength Threshold (High)" (default 4.0, fully adjustable): any scene using a 3D Strength above that number automatically gets your "High Strength Value," any scene at or below it gets your "Low Strength Value" — using the same settle-then-lock-for-the-whole-scene behavior, Switch Style, and Cut Decision Speed you already have for the normal wide/close-up version. Only means something with Auto 3D Strength actually turned on.

**Added: a second threshold for the 3D-Strength-based Convergence option above, so you can split it into 3 values instead of 2.** Fill in the new "Strength Threshold (Low)" box (leave it empty for the plain 2-value version above) and shot_lock now uses Mid Shot Value too, for any scene whose 3D Strength falls between your two thresholds — e.g. above 3.9 uses your High Strength Value, between 3.7 and 3.9 uses Mid Shot Value, and at or below 3.7 uses your Low Strength Value.

**Added: a new "closest match" way to use the 3D-Strength-based Convergence option, so Mid can have its own number too.** New "Strength Match Mode" dropdown — leave it on "range" (default, the cutoff-line behavior above, unchanged) or switch it to "nearest": give each of your 3 values its own single reference number (High/Mid/Low Strength Threshold) and the scene just uses whichever one its real 3D Strength is closest to, instead of drawing lines between them. Leave "Strength Threshold (Mid)" empty to compare only High vs. Low.

**Added: a new "Scan 3D Strength..." button that previews a whole movie's 3D Strength scene-by-scene, without converting it.** It decodes the whole file and works out what Auto 3D Strength would use for every scene — no depth model, no 3D warp, no inpainting, no encoding — so it finishes in a fraction of the time a real conversion takes. Works even with the "Auto 3D Strength" checkbox off; it always uses whatever Mode/Auto Range/Auto Stability/Invert you currently have set, since the whole point is helping you decide those before committing. Saves a text file next to your input video and shows a quick summary — every distinct 3D Strength value found and how many scenes used it, plus the whole movie's time-weighted average.

**Improved: "Scan 3D Strength..." runs noticeably faster.** It now hands the AI model several frames at once instead of one at a time, cutting real measured time by about 40% on a test clip — same results, just quicker.

**Added: a "Faster Scan (approximate)" checkbox for Scan 3D Strength, for when you want speed over exact precision.** Off by default — the normal scan stays exactly as accurate as before. Turn it on and it also decodes the video at a smaller size and hands the AI even more frames at once, roughly doubling the speed again on a real test — the scenes found stay the same, but the exact strength numbers can shift a few tenths from the full-precision scan. Good for a long movie when you want a quick first look.

**Added: a "Close-Up Strength" setting for Auto 3D Strength, so close-ups can reach farther without disturbing your wide/medium shots.** Previously, the only way to make the AI use more of your Auto Range was to raise 3D Strength itself — but that always dragged your wide and medium shots up with it too, even ones you were already happy with. This new box (under Show Advanced Settings, empty/off by default) lets close-ups keep climbing toward your Auto Range (max) on their own, completely independently — everything from wide up through a medium shot is guaranteed untouched either way.

**Added: a "Wide Strength" setting — the exact mirror of Close-Up Strength, for the other end.** Also under Show Advanced Settings, empty/off by default. Raising 3D Strength to get more punch out of your medium shots still nudges nearly all of your wide shots upward too — only the single most extreme one is ever fully protected on its own. This box locks the whole wide end in place instead, independently of everything above it. (Note: with Invert checked, Close-Up Strength and Wide Strength swap which real shot type they affect, same as Invert already does for everything else.)

**Improved: "Close-Up Strength" and "Wide Strength" now relabel themselves automatically when you check Invert.** Previously you had to remember that Invert swaps which real shot type each box affects, which was easy to get backwards. Now the box names themselves flip the instant you check Invert — whichever label you're looking at always tells you what it's really doing to your footage right now, no mental math required.

**Added: every 3D Strength log (both a real conversion's own log and a Scan 3D Strength preview) now ends with a value-by-value breakdown.** No more counting by hand — the log now lists every distinct 3D Strength value that was actually used and how many scenes landed on each one, most common first. Also fixed a subtle counting bug this turned up: two scenes that visibly show the same number (like 3.7) could occasionally get counted as two different values behind the scenes — now fixed, so the count always matches what you actually see.

**Added: "Wide Floor" and "Wide Floor Cutoff" — a true floor for your widest shots, for when Wide Strength alone isn't enough.** Wide Strength locks a single reference point, but a shot that sits a bit further from that point can still drift as you raise 3D Strength, no matter how low you set Wide Strength. These two new boxes (under Show Advanced Settings, empty/off by default) let you say "anything that would land below this cutoff gets forced down to exactly this floor value instead" — a real, hard limit for the whole zone, not just one point. Note: this creates a visible jump at the cutoff rather than a smooth blend, by design. Same relabeling as Close-Up/Wide Strength — with Invert checked, these become "Close-Up Floor"/"Close-Up Floor Cutoff" instead.

**Improved: the 3D Strength log now records every Auto 3D Strength setting actually in use, not just the basics.** Previously the log header only showed the mode/range/typical values — now, whenever you have Invert, Close-Up Strength, Wide Strength, or the Floor/Cutoff pair turned on, the header spells out exactly what was used. No more needing to remember (or dig back through your settings) what produced a given log or scan.

**Improved: the log now always says whether Invert was on or off, instead of staying silent when it's off.** Previously the log only mentioned Invert when it was checked, which made it impossible to tell "Invert was off for this run" apart from "this log is from before this feature existed." Now it always states it plainly either way.

**Improved: "Log 3D Strength per Scene" now writes live, scene by scene, just like the Convergence scene log already does.** Previously this log only appeared once the whole movie finished — if a conversion was cancelled or crashed partway through, you got nothing at all, even for scenes that had already fully processed. Now the file updates after every real scene, so you can watch it fill in as the movie converts, and a cancelled run still leaves a real, correct log of everything that finished before it stopped.

**Added: the scene log now shows each scene's real, unrounded value next to the rounded one actually used.** Scenes often get grouped into the same rounded number (like "3.7" or "3.8"), which can make it look like they're more alike than they really are. Now the log also shows the true, more precise number behind that rounding — e.g. "3D Strength: 3.8 (raw 3.772)" — so you can see whether scenes sharing a rounded value are genuinely similar or just landed on the same bucket by coincidence. This is purely informational; it never changes what's actually applied to your video.

## Update — November 5, 2026

**Fixed: settings could still come back wrong after closing and reopening the app, if you'd loaded a named Preset at any point.** The app was quietly re-applying your last-used Preset's own saved values every time it started, instead of whatever you actually had set up when you closed it — so anything you changed after loading a Preset (without re-saving it) would silently revert on the next restart, which defeated the whole point of auto-save. Now startup always brings back the literal state everything was in when you closed the app, for every setting — Presets still work exactly the same when you load or save them yourself, they just no longer get silently re-applied behind your back on the next launch.

**Fixed: shot_lock's output filename never showed the Cut Transition Smoothing number it actually used.** It was accidentally tied to a different, unrelated checkbox shot_lock doesn't use, so two test runs that only differed by that one setting looked identical in their filenames. Now shows correctly (e.g. `_cutsm36`) whenever Switch Style is snap_ramp and that value is above 0.

**Fixed: the GUI could freeze for a couple of seconds while you were picking settings.** Caused by yesterday's new auto-save feature — it was saving every 15 seconds, and on this app's large number of settings, each save genuinely takes a few real seconds to finish, freezing the window while it does. Now it saves every 90 seconds instead of every 15, so that unavoidable pause happens far less often. Still far better protected than before auto-save existed (losing at most the last minute and a half of changes on a crash, instead of everything since you last closed the app normally).

**Added: shot_lock can now detect "mid shots" too, with its own value, plus a scene log that counts how many of each shot type it found.** Previously shot_lock only ever chose between two values (Wide / Close-Up). It now also recognizes shots that are genuinely neither — a new "Mid Shot Value" setting (default 0.475, halfway between Wide and Close-Up) — using the same AI judgment it already had, just reading its wide-to-close-up scale in three bands instead of two. "Log Convergence Value per Scene" now also tags each scene row `[Wide]` / `[Mid]` / `[Close-Up]` and adds a one-line total at the bottom, e.g. "Shot classification: 12 wide, 4 mid, 9 close-up (of 25 scenes)" — only for shot_lock, every other Convergence mode's log is unchanged.

**Added: Mid Shot Value can now be left empty to turn it off entirely.** If you don't want shot_lock's new middle tier at all, just clear the "Mid Shot Value" box — every shot then gets a plain Wide-or-Close-Up decision at the halfway point, exactly like before the Mid Shot feature existed. The filename and the file's saved settings skip that part entirely when it's off, instead of showing a confusing blank value.

**Added: a 4th shot_lock Switch Style, "ease," for an invisible transition between scenes.** `snap_ramp` eases between your two locked values at a constant speed with a hard start and stop, which can still look like a visible, mechanical transition even with Cut Transition Smoothing turned up. "ease" keeps the exact same locked decision — every scene still uses exactly one of your two values, never anything in between — but glides there with a smooth, naturally-tapering motion instead (the same style depth_percentile/clip_shot's own smoothing already uses), so the change blends in instead of standing out. Cut Transition Smoothing has no effect in this mode; it uses Convergence Smoothing's own value instead.

**Added: a new "Cut Decision Speed" setting for shot_lock, so the switch between scenes can be fast AND invisible at the same time.** Previously, how long shot_lock waited after a cut before deciding which value to use was always tied to Convergence Smoothing — so turning Convergence Smoothing up for a nicer "ease" glide also made the decision itself land later, after you'd already noticed the scene change. This new box lets you set the decision speed separately: leave it empty (the default) and nothing changes; set it low while keeping Convergence Smoothing high, and the decision happens right at the cut — hidden by the cut itself — while everything else still glides smoothly.

## Update — November 4, 2026

**Fixed: "Log 3D Strength per Scene" could be checked on and still never produce a file, with no error shown.** This log (a text file saved next to your finished video, listing the 3D Strength used scene-by-scene) was being skipped on a normal single-movie conversion — the most common case there is — because of a timing mix-up in when the save step looked for the data it needed: it checked too early, before that data had actually been built up during the conversion, saw nothing, and quietly gave up without telling you. Convergence's own separate per-scene log was never affected by this and kept working the whole time. Fixed now — the save step checks at the right moment instead. Takes effect on your next conversion.

**Improved: "Log 3D Strength per Scene" now shows real scene boundaries even if you never use Scene Detection for the actual conversion.** Without Scene Detection on, Auto 3D Strength has always made its own best guess at where one scene ends and the next begins — a quick visual-similarity check, good enough to drive the 3D Strength itself, but not as precise as a real scene scan. Until now, that same rougher guess was also what this log used to split up its "Scene N" rows, so if you also had Convergence's own per-scene log on, the two files' scene numbers wouldn't line up with each other. Now, whenever either per-scene log is turned on, both reuse the same one real scene scan for their row boundaries — so they match — without changing how the 3D Strength itself actually gets chosen during conversion at all. Takes effect on your next conversion.

**Fixed: running different Convergence Plane modes (Shot Type, Subject Track, Full Frame, Face Detect, Subject Lock) with otherwise identical settings could silently overwrite each other's output files.** The output filename only ever recorded that *some* automatic Convergence mode was used, never which one — so two runs that only differed by which Convergence mode was picked came out with the exact same filename, and the second run quietly replaced the first run's video and log files with no warning. The filename now always names the specific mode (e.g. `acsodtrack`, `acclipshot`, `acfacedetect`) so every combination gets its own unique filename from now on. This only affects new filenames going forward — it can't recover anything already overwritten.

**Added: Auto 3D Strength can now work backwards — wide shots get the strongest 3D pop, close-ups get the gentlest.** Previously it only ever worked one way (wide = least, close-up = most), modeled on how a real stereo camera behaves. A new "Invert (wide = more, close-up = less)" checkbox underneath Auto 3D Strength's other settings reverses that, for anyone who prefers the opposite look. Everything else about Auto Range (the min/max numbers you set) keeps the same meaning — only which shot type each number applies to flips.

**Added: a new Convergence Plane mode, "shot_lock," that locks the screen depth to exactly two values you choose, depending on whether a shot is wide or close-up.** Every other automatic Convergence mode works out a fresh number for each scene from that scene's own picture content, which can land anywhere — this new mode skips that entirely: an AI model judges wide vs. close-up, and the screen depth snaps to whichever of your two numbers (new "Wide Shot Value" / "Close-Up Value" settings) matches. A new "Switch Style" setting controls how it moves between the two: jump instantly, jump but ease into it over a few frames (recommended), or skip the hard jump altogether and slide smoothly between the two based on how wide/close-up each shot really is.

**Fixed: shot_lock's "snap" and "snap easing" styles weren't actually snapping to your two chosen values if you don't use Scene Detection.** They were quietly falling back to a slow drifting behavior instead, so the logged values never actually touched your Wide Shot Value or Close-Up Value — found immediately on a real test run. Fixed: shot_lock now snaps the moment its own wide/close-up judgment changes, with no need for Scene Detection at all. Takes effect on your next conversion.

**Fixed: shot_lock's "snap" and "snap easing" styles could jump around mid-shot instead of staying steady for the whole scene.** The fix above made it react so eagerly that a shot sitting right on the edge between "wide" and "close-up" could flicker back and forth several times within one continuous shot. Fixed properly this time: shot_lock now waits for a real scene change, takes a brief moment to confidently decide which of your two values that new scene should use, then locks to it and holds completely steady until the next real scene change — exactly "changes once per scene, stays steady" as asked. Takes effect on your next conversion.

**Added: clip_shot Convergence mode can now push wide shots up too, not just close-ups down — and how strong that push is is now adjustable.** Previously clip_shot only ever pushed the screen plane toward more pop-out on close-ups, and left wide shots completely untouched, by a fixed amount you couldn't change. A new "Also Push Wide Shots Up (clip_shot)" checkbox, off by default so nothing changes unless you turn it on, makes wide shots push the screen plane the other way (toward more recede) by the same amount — and a new "Bias Strength" setting (default 0.25, matching the old fixed behavior) now controls how strong that push is in both directions at once.

**Added: every setting — including Input and Output — now saves itself automatically every 15 seconds while the app is open, not just when you close it normally.** Before this, your settings were only remembered if you closed the app the normal way; a crash or force-closing it (Task Manager, a power loss) during a long conversion lost everything you'd changed since the last time you closed it cleanly. Now it's always saving quietly in the background, so reopening the app after any kind of exit brings back what you actually had set up.

**Fixed: "Cut Transition Smoothing (frames)" wouldn't let you type anything over 30.** That limit was leftover from before shot_lock existed, which can benefit from longer, gentler transitions since it jumps between two full values instead of smaller automatic adjustments. Raised to 120.

**Fixed: Auto 3D Strength's new "Invert" checkbox was built, but never actually appeared in the app.** It was added to the wrong copy of the Auto 3D Strength controls — 3DECKER keeps its own separate set of these controls because the add-on's own version doesn't fit this app's layout, and the checkbox ended up only in the unused copy. Moved it into the real, active one. If you looked for it and couldn't find it, it's there now (after restarting the app).

**Fixed: shot_lock's Wide Shot Value / Close-Up Value weren't actually being used at face value.** A real user comparison caught it: setting Convergence Mode to "constant" at 0.30 looked clearly different from shot_lock locking to that same 0.30. Your two shot_lock numbers were quietly being run through the same depth-curve adjustment the five other automatic Convergence modes correctly need (but shot_lock doesn't) — so 0.30 wasn't really landing at 0.30. Fixed: shot_lock's two values now behave exactly like typing that number directly into "constant" mode. Takes effect on your next conversion.

## Update — November 3, 2026

**Changed: "Free GPU memory while paused/idle" is now ON by default.** Previously, cancelling or finishing a job (or clicking Suspend) left every loaded model sitting on the graphics card, holding onto several GB of VRAM until you started another job or closed the app entirely — on purpose, so the next job would start instantly. Most people would rather see that memory actually released, so that's now the default: VRAM drops back down right after Cancel/Finish/Suspend, and the next job just takes a few extra seconds to reload. If you'd rather keep the old fast-restart behavior, just uncheck the box — nothing else changes.

**Improved: Face Detect convergence mode runs noticeably faster on high-resolution video, with no change in accuracy.** It was detecting faces at the video's own full resolution every single frame — on a 4K source, around 30% slower than Shot Type (clip_shot), even though both modes are meant to be a similar cost. Faces don't need 4K detail to find, so it now shrinks the frame first (the same trick already used elsewhere for subject tracking), while still reading the actual depth at full detail once a face is found. Small/distant faces are still found just as reliably as before — the minimum face size it looks for was adjusted to match, so nothing that used to be detected silently stops being detected.

**Removed: "Check/Install Nagadomi Update Now."** This button let you pull updates directly from the original nunif project this fork is built on, separately from 3DECKER's own updates. It's being removed because it's genuinely dangerous: 3DECKER's own code and the original project's code have grown apart enough by now that the clean, safe way to pull those updates in essentially never works anymore — which meant this button almost always fell back to a much rougher method that replaces your entire 3DECKER installation with the plain, unmodified original tool, silently discarding everything that makes 3DECKER 3DECKER. This is exactly what happened to a real user who clicked it. Reviewing what's new upstream will still happen from time to time, but from now on anything worth having gets carefully re-added to 3DECKER by hand and tested, then arrives through the normal "Install 3DECKER Update Now" button like everything else — never through a button that can wipe your install.

**Added: three new depth models — `Ultimate_DAV2_UL`, `Ultimate_DAV2_S`, `Ultimate_DAV2_B`.** These are newer community-trained depth models, carefully brought over from the original nunif project after reviewing what else was new there (see the removal above). Like a few other depth models already in 3DECKER, these require you to agree to their license and manually place the checkpoint file yourself — they won't download automatically, and the dropdown only shows them once you've done that. See `iw3/README.md` for exactly where each checkpoint file goes and where to download it from.

## Update — November 2, 2026

**Fixed: running two conversions at once could max out the whole graphics card the moment either one reached the Frame Interpolation (RIFE) step — a real VRAM leak, not just heavy settings.** If a conversion used an inpainting stereo method (like MLBW with inpainting) on video, a behind-the-scenes buffer of a few recent frames — kept for smoothness between frames — wasn't being released along with everything else right before Frame Interpolation/Upscaling started, the way it's supposed to be. On its own that's a few hundred MB to around 1GB per job, but combined with a second job doing the same thing at the same time, it was enough to push a high-end card to its limit and slow both jobs to a crawl. This is now released properly, so VRAM usage during Frame Interpolation should match what it uses when run by itself, as expected — even with Dual-Pass Depth Blend's inpainting methods or multiple jobs running together. Takes effect the next time you start a conversion; already-running jobs aren't affected by this fix.

**Fixed: several more of the same kind of VRAM-not-released issue, found by checking every feature with the same design.** After fixing the one above, every other feature that keeps its own short-term memory between frames was checked the same way. Found and fixed the same problem in: the Video Depth Anything models (VDA_S/B/L and their Metric versions — likely the biggest of this batch, since this model naturally keeps a window of several recent frames in memory), the streaming Video Depth Anything models (VDA_Stream_*), the separate Depth Anti-Aliasing refinement step, and the small running-average memory used by several Convergence Plane auto-modes (depth_percentile, face_detect, sod_track, clip_shot, and sod_v1's Subject Lock) — that last group is small enough (a few KB) that it was never going to be the cause of a maxed-out card on its own, but it's the same bug, so it's fixed too for correctness. None of this applies to the two jobs already running tonight.

**Fixed: Limit Bitrate could fail outright on 10-bit, HDR, or Dolby Vision videos.** Running "Limit Bitrate an Existing File" on a 10-bit source (as most HDR and Dolby Vision movies are) could crash with an "Unknown pixel format" error during its own re-encode step, instead of actually capping the bitrate — leaving you with the original, uncapped file. The re-encode was asking the graphics card's encoder for a format name it doesn't understand; it now asks for the right one, the same way every other part of this app already correctly does for 10-bit video on NVIDIA GPUs.

**Fixed: using "Compile" kept extra VRAM tied up through Frame Interpolation, even after the fixes above.** Watched this live on two real jobs: the earlier VRAM-release fixes worked, but a noticeable amount (around 4-5GB per job) was still stuck during RIFE whenever "Compile" was turned on. Compile mode optimizes the model for speed in a way that keeps its own separate chunk of GPU memory, which simply moving the model out of the way doesn't touch. It's now properly let go of before Frame Interpolation starts (and quickly restored afterward, at no real cost) whenever Compile is on; completely unchanged if Compile is off.

**Fixed: a job's own log file could show only the crash's name (like "AssertionError") with no other detail about what actually went wrong.** The log now also writes the full technical detail behind any crash, not just its one-word name — so if a conversion fails, the log is actually useful for figuring out why. Takes effect the next time you restart the app (an already-open window keeps running on its old code until then).

**Fixed: "Install Update Now" could fail with a scary "Access is denied" message, and the update would stop partway through — with no clear explanation why.** This happened because 3DECKER itself was still running and already had one of its own files open at the exact moment it tried to replace that file — Windows won't allow that, the same way you can't save over a document another program already has open. When this happens now, you'll get a clear message explaining exactly what happened and what to do: close 3DECKER completely, then double-click `update.bat` in your installation folder (outside the app) to finish safely. (Found from a real report — thanks to Steve for flagging it.)

## Update — October 29, 2026

**Improved: "Log Convergence Value per Scene" now writes itself live as the movie converts, instead of waiting until the whole thing finishes.** The file updates after every scene that completes, clearly marked "IN PROGRESS" until the movie is actually done — so if you cancel a job, or it crashes partway through, you still get a real log of every scene that finished before that happened, instead of nothing at all like before.

**Fixed: 11 settings were silently never remembered between restarts, even though the app does remember everything else automatically.** Including the Hybrid Frame Rate "Action %" box, the Dual-Pass Depth Blend inpainting overlap fields, Subpixel Z-Splat's blend temperature, the 3D Blu-ray/MVC bitrate fields, the Dolby Vision/RIFE frame-count tolerance fields, the Standalone RIFE tool's own copies of a couple of these, and Standalone Sharpen's strength. Each one quietly reset to its original default every time the app was reopened, with no warning that anything was wrong. All 11 now save and restore correctly like every other setting. (Checked at the same time: Auto Range min/max and the Convergence Plane settings, both separately reported as suspect, turned out to already be working correctly.)

**Improved: "Restore Audio & Subtitles" now tells you a lot more about what it's doing while it runs — useful since this step can take close to an hour on some movies.** It now lists exactly which audio and subtitle tracks (with their language) are being restored before it starts, gives you a sense of scale ("muxing ~X GB combined") plus a rough, clearly-labeled time estimate for it (e.g. "very roughly 2 min–17 min, depending on your disk speed — this is a guess from file size alone, not a real measurement"), and clearly flags it when a specific movie's audio needs a slower re-encode instead of a quick copy — which is a real reason some movies take noticeably longer than others at this step. All of this now shows up live, in the Output panel and job log, while it's running — previously, this step's own status messages only appeared all at once after it had already finished.

**Fixed: "Log Convergence Value per Scene" only ever gave a real scene-by-scene breakdown if Scene Detection was also turned on.** With Scene Detection off, the log fell back to one single average for the entire movie, because it had no other way to know where one scene ended and the next began. Turning Scene Detection on just for the log wasn't a great trade either, since it also changes how Flicker Reduction settles after a cut — a real side effect on the actual conversion you might not want. Now the log quietly figures out the real scene cuts on its own, purely for its own bookkeeping, without switching on Scene Detection or touching anything else about how the video gets converted — so you get a real per-scene log either way.

## Update — October 28, 2026

**Fixed: updating could show repeated, scary-looking "Access is denied" / "Download failed" messages during the Python package step — even though the update always actually finished correctly.** Two unrelated features (one of the AI depth models, and the Windows screen-capture feature) each separately try to pull in a plain version of the same video library this app already has the correct version of installed — something already guarded against (see October 27 below) so it could never actually break anything, but the guard worked by letting the failed attempt happen and then fixing it up afterward, which is why it kept showing up every single update. It's now headed off before it can even start, so that step no longer tries, fails, retries, and downloads ~44MB for nothing, twice per update. Nothing about what actually gets installed changes — this only removes the noise.

## Update — October 27, 2026

**Added: three new Convergence Plane modes — "depth_percentile," "clip_shot," and "sod_track."** Convergence Plane decides where the "screen depth" sits — the point that looks like it's exactly at the screen surface, with everything else popping toward or receding from it. Until now there were three choices: a fixed value, or one of two AI auto-pickers (sod_v1, face_detect). Three more are now available, all real and fully working, selectable from the same dropdown in the app and on the command line:
- **depth_percentile** — no AI model at all. It uses the Convergence Bias value against the WHOLE frame's own depth range instead of one AI-picked subject, so it's free (no extra processing cost) and works on any content.
- **clip_shot** — the same idea as depth_percentile, but a CLIP AI model looks at whether each shot is a close-up or a wide shot, and automatically nudges things toward a bit more pop-out on close-ups while staying neutral on wide shots. If its model can't be downloaded, it just behaves exactly like plain depth_percentile instead of failing.
- **sod_track** — like sod_v1, but instead of re-picking the subject completely fresh every single frame, it picks the subject once per shot and then a real video-tracking algorithm (the same kind used in video editing software) follows that exact subject's appearance continuously from frame to frame. This is different from the existing Subject Lock setting, which only controls how often sod_v1 is allowed to switch which freshly re-detected region it's using — it doesn't actually track anything across frames the way sod_track does.

All three share the same Convergence Smoothing, Hold Steady Per Scene, and Cut Transition Smoothing controls the existing auto modes already use. Every control's tooltip explains the new modes in the same plain-language style as everything else.

**Added: an "Auto" option for Hybrid Frame Rate's "Action %" field — instead of picking one fixed percentage yourself, 3DECKER can now figure out the right split for each movie on its own.** There's no single best percentage for every movie — a slow dialogue-heavy film and a constant-action movie genuinely call for different splits. Hybrid Frame Rate already measures how much motion is in every scene before deciding anything; Auto mode uses that same information to find THIS movie's own natural break between its calmer and busier scenes and splits there automatically, instead of you having to guess a number. If no clear break is found, it safely falls back to the same 50% default as before. Either way — whether you typed a fixed number or used Auto — the percentage actually used is now printed both live in the Output panel while it's running and in the saved job log, so you can always see what it picked. Just select "Auto" from the "Hybrid: Action %" dropdown; leaving it on a fixed number works exactly as before.

**Added: Hybrid Frame Rate is now also available in the Standalone RIFE Tool, not just the main Processor tab.** Same feature, same "Hybrid: Action %" field (including the new Auto option above) — the Standalone Tool scans the file you point it at directly, since it doesn't have the main tab's separate "original movie" concept. Off by default, same as the main tab.

**Fixed: using Hybrid Frame Rate in the Standalone RIFE Tool could make the whole app appear frozen on Run.** Real bug, caught the same day the feature above shipped: turning Hybrid Frame Rate on and clicking Run made it scan the file for scenes and motion *before* the usual "working in the background" step started — on a real movie, that scan could take a while, and during it the whole window stopped responding (no progress, Cancel didn't work) instead of just showing you it was busy. Fixed by moving that scan into the same background step everything else in this tool already uses — the window now stays responsive the whole time, shows "Scanning for Hybrid Frame Rate..." while it works, and Cancel now actually works during that step too.

**Improved: that same Hybrid Frame Rate scan now shows a real progress bar with percentage, speed, and ETA, instead of just a plain "Scanning..." message.** Same style as the progress bar RIFE itself shows right after — so it reads as one continuous progress experience instead of a blank wait followed by a detailed one.

**Fixed: the Standalone RIFE Tool never actually showed what percentage Hybrid Frame Rate's Auto mode picked (or anything else that scan step reports) in its own Output box.** The message was real and correct — it just had nowhere to go, since the Standalone Tool wasn't capturing that particular kind of message like it already does for everything else in its Output box. It now shows up there too, same as it already does on the main Processor tab.

**Fixed: a real reported slowdown with the new "sod_track" Convergence Plane mode — roughly half the usual speed on 4K content.** Real cause, confirmed: the part of sod_track that follows the subject between frames was running on the full 4K image every single frame, which is far more work than it actually needs. It now works on a smaller copy of the frame for that tracking step specifically — the subject detection itself (and the final 3D depth result) still uses the full-resolution image exactly as before, so this is a pure speed fix with no change to picture quality.

**Fixed: a fresh install could still fail to run "sod_track" even after the fix above, because the underlying package list hadn't been updated to match.** The two real installs that hit this were fixed by hand, but the actual install requirements this app installs from hadn't caught up — so a brand-new install (or a future update) would have quietly run into the exact same failure again. Now fixed at the source, so it's correct for every install going forward, not just the two that were patched by hand.

**Fixed: a real update could fail outright with a confusing error, or worse, silently undo the fix above, because of other unrelated packages this app depends on.** Two separate features (one of the AI depth models, and the Windows screen-capture feature) each pull in their own separate package that, on its own, wants a plain (non-"sod_track"-compatible) version of the same underlying library — which could either stop an entire update partway through (skipping model/tool updates that come after it), or, if it happened to succeed, quietly put the wrong version back in place. Update and install now specifically guard against both, after every step that could cause it, so updates complete fully and the correct version always wins, every time.

**Fixed: a real reported crash with "sod_track" on a 4K movie — the whole job could stop partway through with an OpenCV error.** Real cause, confirmed: the speed fix above (tracking a smaller copy of the frame) could occasionally shrink the tracked subject's box down small enough to trip an internal bug in the video-tracking library, crashing the whole job instead of just continuing. It now keeps that tracked box at a safe minimum size, and if anything unexpected still goes wrong, that one shot falls back to a plain subject detection instead of stopping the entire conversion.

**Added: a new optional speed setting for "sod_track" — "Tracking Update Interval."** Even with the speed fix above, sod_track still runs a bit slower than sod_v1 or a fixed value — a real reported ~10% gap on a 4K job. The reason: sod_v1 never has to leave the graphics card at all, while sod_track's subject-tracking step still needs to pull a copy of each frame onto the processor every single frame to follow the subject. This new setting lets you tell it to only actually do that work every 2nd, 3rd, or 4th frame instead of every frame — the frames in between just keep using the last known position. It's off by default (every frame, exactly as before); turning it up trades a small amount of tracking responsiveness for real speed, useful if your content doesn't have fast-moving subjects within a single shot.

## Update — October 26, 2026

**Added: "RIFE Motion Detail" — a new setting to reduce blur/ghosting on fast-motion scenes during RIFE Frame Interpolation.** RIFE creates new in-between frames by tracking how things moved between two real frames; on fast or large motion, that tracking can fail to find a clean match and blends the frames together instead, which is what you see as blur or ghosting. This new setting lets RIFE's own motion-tracking step use more detail (at a real speed cost) specifically to fight that — raise it if you've noticed blur/ghosting on fast-motion scenes in a particular video. Available both on the main Processor tab (next to the other RIFE settings) and in the Standalone RIFE Tool. Defaults to the same balanced middle value RIFE always used before this setting existed, so nothing changes unless you touch it.

**Added: "FX Pop-Out Overlay" — a new standalone tool that makes rain, snow, fire, smoke or sparks visually pop out in front of your already-converted 3D video.** This is a completely separate step from the main 2D-to-3D conversion, and it exists because the AI depth conversion genuinely can't do this part well: rain, snow, fire and smoke are thin, see-through and everywhere on screen, so the depth model just blends them into whatever is behind them instead of giving them their own sense of distance. This new tool works around that entirely differently — you give it your already-finished 3D video and a separate rain/snow/fire effect clip, and it shifts the effect clip itself a little differently for the left eye versus the right eye, which is what makes it look like it's floating out in front of the screen. Two effect-clip types are supported: a plain clip filmed/rendered over black (Screen blend mode) or a clip with real built-in transparency (Alpha Channel blend mode). A Pop Strength slider controls how far out front it floats, and a separate Opacity slider controls how visible it is; there's also a Loop option for a short effect clip and optional Start/End Time if you only want the effect on part of the movie. Find it on the Standalone Tools tab as "FX Pop-Out Overlay."

## Update — October 19, 2026

**Added: "Hybrid Frame Rate" for RIFE Interpolation — the same technique Avatar: The Way of Water uses for its own high-frame-rate release.** New checkbox next to RIFE Interpolate on the main Processor tab. Normally, RIFE interpolation creates genuinely new in-between frames for the *entire* movie. With Hybrid Frame Rate on, 3DECKER automatically figures out which scenes are actually fast-moving (action) and which are calm (dialogue, static shots) — only the busy scenes get real new frames; calm scenes instead show each real frame twice in a row for a lower, more film-like motion feel. The finished file itself still plays back at one constant frame rate the whole way through, so it's just as compatible with any player as a normal RIFE output — nothing about playback compatibility changes. A new "Hybrid: Action %" field controls roughly how much of the movie's *runtime* (not scene count) gets real interpolation, biased toward the busiest scenes first — 50% by default. It finds scene boundaries entirely on its own and is completely independent of Scene Detection/Automated Scene Batch — turning it on does *not* change how your regular conversion behaves, and you don't need to enable either of those just to use this. Off by default.

**Added: "Frame Count Tolerance" can now rescue a Dolby Vision reinjection (RIFE mode) that's missing data for just a frame or two, instead of only refusing.** Some streaming/WEB-DL releases genuinely have a tiny gap in their Dolby Vision data -- a frame or two with no metadata at all, usually from how the file was originally muxed. Frame Count Tolerance already let you allow a small mismatch elsewhere, but this one specific case ignored it completely and always refused outright. Now, within whatever tolerance you've set, a small gap like this gets filled in by reusing the nearest real frame's Dolby Vision data for the missing one(s) -- a reasonable stand-in, not real data for that exact frame, and always clearly announced when it happens. A gap bigger than your tolerance still refuses, exactly as before.

**Fixed: a real frame-count mismatch during Dolby Vision reinjection (RIFE mode) could crash with a raw error screen instead of a clear message.** Caught from a real crash report: a genuine 1-frame mismatch between the Dolby Vision data and RIFE's own frame count was correctly caught and correctly refused -- no Dolby Vision ever got attached to the wrong frames -- but the refusal showed up as a wall of technical Python error text instead of 3DECKER's normal clear one-line explanation. It still refuses the same way for the same reason; it just does so cleanly now, like every other error in this tool.

**Improved: the "Log Convergence Value per Scene" tooltip now explains why you might only see ONE scene in the log.** This log only knows where a scene ends if Scene Detection (or Automated Scene Batch) is also turned on — without it, there's no real cut information at all, so your whole movie gets logged as one combined average instead of a real per-scene breakdown. That's expected, not a bug, but nothing explained it before. The tooltip now says so directly and tells you to turn on Scene Detection if you want the real shot-by-shot version.

## Update — October 17, 2026

**Fixed: the Retroactive HDR/Dolby Vision Reinjection progress bar could visibly jump backward to "Step 3/8" right as a job finished successfully.** Caught from a real job log: the very last internal step (swapping in the finished file) was being mistaken for the earlier "copying" step happening all over again, which could look alarming right at the end of an otherwise completely successful run. Purely a cosmetic progress-display glitch -- it never affected whether the Dolby Vision data actually got attached correctly. Fixed so that step is never reported again once it's genuinely done.

**Added: RIFE Frame Interpolation and Retroactive HDR/Dolby Vision Reinjection now check for enough free disk space before starting, instead of only finding out partway through.** This follows a real report: a 4K Dolby Vision movie ran for over an hour (RIFE roughly doubles the frame count, which makes a much bigger file) before the drive ran out of room and the whole job failed -- and then the follow-up Dolby Vision step failed too, with nothing left to work from at that point. Now, if there isn't enough free space -- on the output drive, or on the system's temp folder, which isn't always the same drive -- 3DECKER refuses right away with a clear message saying how much space is needed, instead of burning an hour (or more) of time first.

## Update — October 15, 2026

**Added: the same "Skip Frame-Count Verification" option, and a Dolby Vision cancel fix, now also apply to RIFE Standalone and the main 2D-to-3D conversion pipeline.** Both were originally only built into the Retroactive HDR/DV Reinjection panel -- now the same fast-but-risky checkbox is available on the Main tab's RIFE section and the RIFE Standalone tool too (same off-by-default behavior). Also found and fixed: RIFE Standalone's own Cancel button had the exact same "doesn't always stop the real background video task" issue that was just fixed for the Reinjection panel.

**Added: an option to skip the frame-count check entirely, for people who want faster Dolby Vision reinjection and are already confident their files line up.** Off by default -- the safety check still runs automatically unless you explicitly check the new "Skip Frame-Count Verification (faster, but risky)" box. Turning it on skips the check that takes up most of the time in this tool, but it's also the only thing that catches a real frame-count mismatch, so a mismatch with it off goes completely unnoticed instead of refusing with a clear reason. The tooltip explains a fast way to sanity-check by hand first if you want more confidence before using it.

**Improved: the log box now marks when each step actually starts, not just the live progress line above it.** The step number used to only show in the little progress label, which overwrites itself constantly -- so scrolling back through the log gave no record of when each step began. Now a clear "[Step 3/8: ...]" line gets added to the log (and the main Output panel) the moment each step starts.

**Improved: the frame-counting steps now show a real, live frame count and decode speed (fps), not just seconds.** For example: "frame 12,345/54,321 (29.97 fps)" alongside the existing time and percentage.

**Improved: Retroactive HDR/DV Reinjection's progress now names which of its 8 steps is running, and shows an ETA.** The progress label now starts with "Step 3/8:" (etc.), so you always know where you are in the process, not just that *something* is happening. The two frame-counting steps (which used to only show seconds decoded) now also show a time-remaining estimate and decode speed, matching what the later steps already showed.

**Fixed: the frame-count check could crash outright on some Dolby Vision files, every time, even after updating the bundled video tool.** On certain real Dolby Vision 4K files, the quick frame-count check was hitting a genuine, still-unfixed bug in the video tool itself (`ffmpeg`) and crashing almost instantly. "Updating" it never helped, because this project always grabbed whatever the newest version was -- and every recent version has carried this same bug since early 2025. The real fix: this project now uses one specific, deliberately chosen version that predates the bug, instead of always chasing the newest one. Verified installing cleanly on a real machine; a few quick command-line tweaks tried first (and mentioned in earlier notes) turned out not to be the actual fix once tested against the real file, and are superseded by this.

**Added: a Cancel button for Retroactive HDR/DV Reinjection.** This was the one Standalone Tool with no way to stop it short of closing the whole program -- which also threw away the log, since nothing had a chance to save it. Now there's a proper Cancel button, same as every other tool: it stops the run cleanly, deletes the half-finished file, and still shows/saves the log of what happened so far.

**Fixed: that Cancel button could leave the progress bar visibly "still running" afterward.** The status text correctly said Cancelled, but the green bar itself kept marching in place instead of stopping, which looked like the cancel hadn't actually worked. The bar now properly stops the moment you cancel.

**Fixed: Cancel could stop the program but leave the real background video task still running.** Confirmed by a real report: clicking Cancel correctly stopped the main process, but the actual `ffprobe` task it had started kept running in the background, visible in Task Manager, until ended by hand. Cancel now actively hunts down and stops that background task too, not just the main one.

**Improved: that same panel now shows the real reason live, while it's still running -- not just after it finishes.** Previously, if the frame-count check had to fall back to its slower backup method, the log box just sat on a static "Running..." message for however long that took (up to an hour), even though the actual reason was already known internally. Now every status/warning line shows up immediately, in both the tool's own log box and the main Output panel, as it happens.

**Improved: the Retroactive HDR/DV Reinjection panel's progress bar no longer goes silent during the slow backup check.** This tool double-checks frame counts by decoding both files; normally that shows live progress, but when it has to fall back to a slower backup method (which large files tend to trigger), the bar used to show absolutely nothing for however long that took -- looking exactly like it had frozen. It now shows "Source (slower backup check): Xs elapsed" (and the same for Converted) so you can see it's still working, just using the slower method.

**Fixed: the Dolby Vision re-attach failure message could show a garbled, unreadable fragment instead of the real reason.** Right after yesterday's fix made the frame-count check explain itself when it fails, a second, older bug got exposed: on a long filename, the message that reports the failure could get cut off in the middle of a word (or even the middle of the movie's own filename), hiding the actual reason and showing nonsense text instead. This only showed up now because yesterday's fix made that message longer than before. Fixed so the failure message is never cut mid-word again -- it keeps whole lines, so the real reason is always readable.

## Update — October 14, 2026

**Fixed: a frame-count check (used by Dolby Vision/HDR reinjection) could silently give up with no explanation.** Before re-attaching Dolby Vision/HDR after RIFE, 3DECKER double-checks the video's real frame count. On a very large file read over a slow or busy network connection, that check could take longer than its one-hour time limit -- and when it did, it used to just give up silently, showing a generic "couldn't determine the frame count" message with no indication of why. Now it tells you plainly when this happens ("timed out after 3600 seconds") instead of going quiet, so you know to just retry it (ideally on a faster connection) rather than suspecting the file itself is broken.

## Update — October 13, 2026

**Added: "Log 3D Strength per Scene" for Auto 3D Strength.** Auto 3D Strength already had a debug option that burns the strength it picked into the corner of the video. Now there's a second, separate checkbox next to it that writes a plain text file beside your finished video instead -- listing which 3D Strength value it used for each scene (with the start/end time of each one) plus one overall average for the whole movie. Nothing is written into the picture itself; it's just a text file you can open afterward to see what Auto 3D Strength decided. Works the same way for a batch/folder of movies -- each one gets its own separate log, matching how the regular log file already works.

**Added: "Log Convergence Value per Scene" for the Convergence Plane.** The same idea as the "Log 3D Strength per Scene" checkbox above, but for the Convergence Plane's own sod_v1 / Face Detect automatic modes. A new checkbox next to "Show Convergence on Video (debug)" writes a plain text file beside your finished video listing the Convergence Plane value used for each scene, plus one overall average for the whole movie -- so you can see what sod_v1 / Face Detect decided without watching the video or burning numbers into the picture. Works for both sod_v1 and Face Detect, and gives each movie in a batch/folder its own separate log, same as the 3D Strength version.

**Added: a "Frame Count Tolerance" setting for automatic Dolby Vision/HDR reinjection after RIFE.** When RIFE smooths out a video's motion, it can occasionally end up with a slightly different number of frames than expected, which used to make the automatic "put the Dolby Vision/HDR back on afterward" step refuse and skip re-attaching it. There was already a setting for this on the standalone "Retroactive HDR/DV Reinjection" tool, letting you say "it's fine if the count is off by a little" -- now the same setting (same choices, same default) is also on the main conversion tab (next to RIFE Interpolation, when Preserve Dolby Vision is also on) and on the RIFE Interpolation standalone tool's own "Original DV Source" section, so this already-existing safety valve works everywhere RIFE and Dolby Vision/HDR reinjection meet, not just in one place.

## Update — October 12, 2026

**Added: drag-and-drop now works on every Standalone Tool, not just the main tab.** Before, you could only drop a file onto the main conversion tab's own Input box -- none of the Standalone Tools (Retroactive HDR/DV Reinjection, Add Subtitle Track, Add Audio Track, Restore All Audio Tracks, Retroactively Tag MKV as 3D, Sharpen, RIFE Interpolation, Limit Bitrate, 3D Blu-ray Import, SBS to 3D Blu-ray MVC, Convert HDR/DV to SDR, 3D Blu-ray ISO to MVC MKV (MakeMKV), VobSub to PGS Subtitle, Upscale with waifu2x, and Search Subtitles) accepted a dropped file at all. Now you can drag a file straight onto any of their own file boxes, and it fills in that exact box -- not the main tab's Input. A tool with more than one file box (for example Retroactive HDR/DV Reinjection's Source, Converted, and RIFE Manifest fields) has each one wired up separately, so you can drop a different file onto each.

**Added: a "build a real MVC .mkv via MakeMKV" option on the standalone SBS to 3D Blu-ray MVC tool.** The main conversion tab has had a checkbox for a while that automatically runs MakeMKV on a freshly-built 3D Blu-ray ISO to also produce a real MVC .mkv file, right after the ISO finishes. The standalone "SBS to 3D Blu-ray MVC" tool now has the exact same checkbox (only available when its Output Type is set to "3D Blu-ray ISO") -- tick it, click Run, and you get both the ISO and a real MakeMKV-built MVC .mkv, one after the other, without having to run the separate "3D Blu-ray ISO to MVC MKV (MakeMKV)" tool by hand afterward. If MakeMKV isn't installed, or the rip itself fails, the ISO you already made is kept either way, and the log explains what happened.

## Update — October 9, 2026

**Fixed: Dolby Vision/HDR10+ reinjection could show a confusing "frame counts don't match" error that wasn't the real problem.** On some systems, a recent update to the bundled video tool could crash while counting a video's frames -- but the crash looked like a normal result instead of an error, so Reinjection (both the standalone tool and the automatic one after RIFE) reported a frame-count mismatch instead of the real cause. It now recognizes a real crash for what it is, shows the actual error, and automatically retries with a slower but more reliable counting method before giving up. A normal, working run is not slowed down at all -- the retry only ever happens after a real failure.

## Update — October 6, 2026

**Added: one Output panel for everything 3DECKER does, and a log file for every run -- always on.** A new "Output" box under the Start button shows what 3DECKER is doing: the messages, warnings and errors from your main conversion, and the full output of each Standalone Tool when it finishes. The same lines are saved to a log file next to each output file, named "<output name>_log.txt". Logs are no longer optional, so the "Write a Log File" tick boxes (on the main tab and on the Standalone Tools tab) are gone. Each Standalone Tool still has its own output box, exactly as before.

**Improved: the Output panel and the log file now also show what the helper programs print during a main conversion (ffmpeg, RIFE, MVC, Dolby Vision and the bitrate step).** Before, you only saw their progress bars. The progress bars still work exactly as before, and the constant percentage and frame-counter lines are left out so the panel stays readable.

**Fixed: the MoGe-3 depth model could crash on a fresh install.** Some installs were missing two Python folders (libs and include) that a part of the MoGe-3 model needs while it runs. Setup and Update now add them automatically, and existing installs get them the next time you update.

## Update — October 4, 2026

**Changed: the default Depth Model is now Any_V3_Mono.** A fresh start (no saved settings yet) now begins with Any_V3_Mono instead of ZoeD_Any_N. It is the sharpest choice for single photos, but it has no memory between video frames, so for video turn on EMA smoothing or pick a VDA_* model. Your saved settings are not changed. The model downloads automatically the first time you use it.

**Fixed: Restore Audio & Subtitles now works for every video in a folder.** Before, a folder conversion tried to restore audio and subtitles from the folder itself, so it could not find each video's original file. Each video now gets its own restored file (its name ends in _alldub), taken from its own original. Converting a single movie works as before.

**Added: 3D TV tag for HEVC Half SBS and Half TB output.** Videos saved as HEVC (x265 or NVIDIA NVENC) with Half SBS or Half TB now carry the same 3D TV signal that H.264 output already had, so TVs and players that read it can switch to 3D automatically. If the tag cannot be written, the finished file is left exactly as it was and a warning is printed in the log. Not yet tested on a real TV or player.

**Changed: Preserve Dolby Vision is greyed out for non-HEVC output.** Dolby Vision can only be kept in HEVC output, so the checkbox is now disabled whenever Video Codec is not an HEVC choice (libx264, libopenh264, h264_nvenc, h264_qsv, utvideo, ffv1). Switch to an HEVC codec and it becomes available again, still set the way you left it.

**Improved: clearer tooltips for Stereo Format, Pixel Format, Limit Bitrate, Auto Resume, and the post-conversion steps.** Stereo Format now recommends Full SBS for 1080p sources and Half SBS for 4K sources, because Full SBS at 4K makes an 8K-wide file that some devices cannot play. Pixel Format recommends yuv420p10le for 10-bit HDR sources and yuv420p for everything else. Limit Bitrate now says that the Bitrate value is used directly as the peak cap. Auto Resume now says that each interruption adds one seam, and that clips of 60 seconds or less are not checkpointed. The waifu2x upscale, RIFE, 3D Blu-ray MVC and Limit Bitrate tooltips now say they also run for each video when you convert a folder. No settings or defaults changed.

**Fixed: the window now remembers its size and position when you restart 3DECKER.** When you close the window, its size and where it sits on screen are saved, and the next start puts it back the same way. If the saved spot is no longer on a connected monitor, or the saved file is damaged, it falls back to the normal default size and position.

**Fixed: the settings no longer jump back to the far left when you change one while the window is narrow and scrolled right.** Changing a setting such as the Method dropdown could snap the sideways scroll back to the left edge and lose your place. The view now stays where you were.

**Fixed: a window width you chose by hand is kept.** If you drag the window narrower, opening or closing a section (such as Depth Pop), switching tabs, or changing a setting no longer snaps it back to full width. The width you picked stays until you resize it again, and it is remembered when you restart. A fresh start still fits the window to its contents.

**Fixed: Limit Bitrate could switch itself off when you changed the Video Format or Video Codec.** On the NVIDIA codecs (H.264 and H.265 NVENC), changing the format or codec, or loading saved settings, could untick Limit Bitrate and hide the Preview Peak Bitrate button. It now stays on, as you set it.

**Fixed: the 3D Blu-ray ISO Extract tool's MVC Bitrate was capped at 40 Mbps.** The "MVC .mkv, Auto-crop applied" layout now accepts up to 62.5 Mbps, the same combined ceiling the other 3D Blu-ray MVC tools already use. The number is the combined total for both eyes together, and the tooltip now says so. This layout always writes a .mkv file, so the higher limit applies there.

**Changed: the Half Precision (FP16) tooltips now warn about ghosting.** Testing showed FP16 can produce ghosting in fast scenes. FP32 (off) remains the recommended setting for the best picture. FP16 is still there for speed when you want it.

**Fixed: the 3D Blu-ray MVC options stayed greyed out after restarting with a preset set to "Alongside SBS/TAB output".** Switching the mode to Off and back was the only way to get them back. They now enable correctly on startup and when loading a preset.

**Improved: the leftover pre-audio file is removed automatically after Restore Audio & Subtitles.** When a job ends with an `_alldub` file, the earlier file it was built from (the same video with fewer audio/subtitle tracks) is deleted automatically, so you keep just the `_alldub` version. The earlier file is only deleted when every check passes (same length, Dolby Vision still there, and the restored file is real). If any check fails, nothing is deleted and the log says why.

**Improved: the "?" help buttons now appear on every settings tab.** Before, only some sections had one. Now every setting with a description has a small "?" next to it across all tabs, including the Standalone Tools. Click it to open that setting's full description in a text file.

**Fixed: the update could stop with "ffmpeg update FAILED" when the download was incomplete.** The updater now retries the ffmpeg checksum download once. If it still fails, it keeps the ffmpeg you already have and shows a warning, instead of stopping the whole update.

**Improved: the Video Encoding section fits on first open, and settings have "?" help buttons.** The Video Encoding box no longer gets cut off on the right when the window first opens. Many settings now have a small "?" next to them. Click it to open that setting's full description in a text file, instead of right-clicking. Right-click still works too.

**New: Limit Bitrate can now be applied to a finished video.** A new Standalone Tool lets you pick an existing file, set a bitrate limit, and get a capped copy next to it, without redoing the whole conversion. Your original is never changed. If the file has Dolby Vision, you can give the original source so the Dolby Vision is put back afterward. There's also a command-line version.

**Fixed: Dolby Vision could be lost in a job that used RIFE, Restore Audio & Subtitles, and Limit Bitrate together.** The Limit Bitrate re-encode ran after RIFE and then could not re-attach the Dolby Vision, because it compared frame counts against the original movie. RIFE doubles the frames, so the check always refused and the final file had no DV. The re-attach now uses RIFE's own frame map, so Dolby Vision survives that combination. Jobs without RIFE are unchanged. Re-run any affected job to get a file with Dolby Vision.

**New: the Standalone RIFE Tool can process a whole folder.** Choose a folder instead of a single file and every video in it gets RIFE-interpolated, one after another, with no need to pick each file. Files that already have a RIFE output are skipped rather than overwritten. Each file still gets its own Dolby Vision and codec warning before the batch starts, so you can skip just the ones you don't want. If one file fails, the rest keep going, and a summary at the end lists what was done, skipped, or failed.

**New: "Preview Peak Bitrate" — check whether Limit Bitrate would kick in before converting a whole movie.** A new button sits right next to the Limit Bitrate checkbox (it appears once Limit Bitrate is checked on an NVIDIA codec). Click it and the app converts a short, roughly 3-minute sample from the middle of your movie using your current settings, then tells you the expected peak bitrate, your limit, and whether Limit Bitrate would likely trigger on the full run. It's an estimate from a short sample, not a guarantee for the whole movie: a short burst elsewhere can still push the real peak higher. It really converts the sample, so it takes some time and uses your GPU, and it only works on a single video file.

**Fixed: the 3D Blu-ray MVC bitrate cap was stuck well below what the format actually allows.** Research into decker's question "can I keep more quality here" found the field's old "40" ceiling was actually the wrong number — the real Blu-ray 3D combined limit for a real disc is 60, and the old number was quietly the *2D-only* Blu-ray limit misapplied to 3D. Also found and fixed the same stale limit hiding in a second, less obvious code path (Direct MVC mode), so both ways of building a 3D Blu-ray file now use the correct ceiling. For an MKV/M2TS file that isn't meant for a physical disc player, the ceiling goes even higher (62.5), since the stricter disc-hardware limit genuinely doesn't apply there. The tooltip was also quietly wrong this whole time — it said "per eye" when the number is actually the combined total for both eyes together; now says so correctly.

**New: right-click any setting to read its full tooltip in a bigger window.** Many of this app's tooltips carry real, detailed explanations that don't always fit comfortably in the small popup that disappears the moment your mouse moves. Right-click any field, checkbox, or dropdown with a tooltip and pick "View Full Help Text" — it opens the same text in Notepad, where you can zoom in, search, or copy it freely. Works everywhere in the app automatically; nothing you need to turn on. The one known gap: a couple of slider-style number fields (Divergence/Convergence/Foreground Scale adjustments) don't support this yet, due to how those particular controls are built internally.

**Fixed: the 3D Blu-ray ISO-to-MVC-MKV tool (via MakeMKV) was silently dropping a real second audio track.** Same-day follow-up to the video fix just below — decker caught this too, by comparing the original disc's audio tracks against the converted file's. Turns out the real 3D video fix accidentally inherited MakeMKV's own "pick one representative track per language" default, which dropped one of two genuinely different audio tracks on the disc. Now keeps every real track the disc actually has, confirmed against the real file: both audio tracks present, all subtitles intact, the real 3D video data still correct.

**Fixed: Limit Bitrate's own re-encode step could make the progress display look stuck.** A real report mid-job: a file was genuinely being created on disk (Limit Bitrate quietly doing its job), but the step indicator stayed frozen on the previous step's label with no progress shown, making it look like nothing was happening. It now properly tells the app "capping peak bitrate now," so the step display stays accurate and honest about what's actually running.

**Improved: the Limit Bitrate step now shows a real progress bar.** While Limit Bitrate re-encodes an over-limit file, the bar shows a percentage, the speed, and the time left, the same as the other steps. If the length of the video cannot be read, the bar just shows that the step is running, with no made-up percentage. Cancel now stops this step right away and keeps your original file.

**Fixed: the 3D Blu-ray ISO-to-MVC-MKV tool (via MakeMKV) was ripping the wrong video entirely, not just missing a tag.** Follow-up to the fix just below — turns out the real problem went deeper than a missing label. The tool was pointing MakeMKV at the `.iso` file directly, which silently skips the disc's actual two-eye 3D data; and even when pointed at the real disc, MakeMKV excludes the 3D video track by default (you have to manually check a box for it in MakeMKV's own program, which is exactly the hint that cracked this open — thank you for catching that and testing it yourself). Now mounts the ISO as a real drive and explicitly tells MakeMKV to include the real 3D stream, confirmed by checking the actual video data — not just a label — and it now exactly matches a reference file ripped by hand through MakeMKV's own program.

**Fixed: the 3D Blu-ray ISO-to-MVC-MKV tool (via MakeMKV) wasn't tagging the output as 3D.** A real user report: a real 3D short film ripped through this tool came out missing the data that tells a 3D-aware TV/player "this is stereoscopic content" — MakeMKV's own raw output doesn't reliably include it. Now tags the result the same proven way this app's own other MVC tools already do, confirmed working by testing it directly against the actual real file that had the problem.

**New: the main Processor tab's RIFE step now has a "Half Precision (FP16)" checkbox too.** Same faster-on-NVIDIA option as the Standalone RIFE Tool below, now available for the "Interpolate frames with RIFE after conversion" step of a normal conversion. It is off by default, and the default stays full precision (FP32), which is the recommended setting for accuracy. Turn it on only if you want the extra speed and accept that its picture-quality impact has not been independently reviewed. It has no effect when RIFE runs on CPU.

**New: the Standalone RIFE Tool now has a "Half Precision (FP16)" checkbox.** A faster way to run RIFE's AI step on a real NVIDIA GPU, found while researching whether other tools' speed claims held up (they mostly didn't, but this did). It had a real crash bug when first tried on real hardware — found and fixed the same day, then confirmed working correctly end-to-end on a real test (right codec, right color depth, Dolby Vision reattached successfully afterward). Leave it unchecked for the normal behavior; check it if you want to try it for extra speed. Does nothing if your GPU dropdown above is set to CPU — harmless, just has no effect there.

**New: the Standalone RIFE Tool now warns you before running if your video has Dolby Vision/HDR10+ and the output is still set to H.264.** A real incident: decker ran RIFE on a Dolby Vision source with the Output Codec left on its default, and the HDR/DV data could never be put back afterward — it can only ever be reattached to an H.265/HEVC file, so the whole RIFE pass had to be redone from scratch. This tool's Output Codec dropdown already had HEVC choices and a tooltip explaining why, but nothing actually checked your file and spoke up before it was too late. Now, clicking Run checks your real file for Dolby Vision/HDR10+, and if it finds some while Output Codec is still on H.264, it asks you to confirm before proceeding — pick an HEVC option, or say you want H.264 anyway for your own reason. It never changes your dropdown choice for you, and it stays completely silent if your file has no HDR/DV or you've already picked an HEVC option.

**Fixed: Dolby Vision could fail to reattach after RIFE on Windows, leaving the file without DV.** A real user report: running RIFE on a Dolby Vision source could fail at the very last step of putting DV back onto the finished file, with the file left unchanged (no DV) and an error about a file "being used by another process." Root cause: a real, known Windows quirk — right after that last file gets written, something else on your system (antivirus scanning it, OneDrive or another cloud-sync tool watching the folder, Windows' own search indexer) can briefly grab a lock on it for a split second, right as 3DECKER tries to move it into place. It now waits and tries again a few times if this happens, which should ride out that brief lock without adding any real delay to a normal run.

## Update — October 3, 2026

**Fixed: RIFE frame interpolation could produce a visible morph/warp effect right at a hard scene cut.** A real, confirmed gap: RIFE had no awareness of scene cuts at all, so it would try to smoothly blend between two completely unrelated frames whenever a cut happened to fall where it was generating an in-between frame — producing a brief, visible warping artifact right at the cut. It now reuses this app's own existing scene-detection data (already available if you've used Scene Detection or Scene Batch on that source) to recognize a cut and duplicate the nearest real frame there instead of blending across it — exactly how an ordinary, non-interpolated hard cut already looks, an instant change rather than a smooth morph. Costs nothing extra when that scene data is already available, and never forces a new scan on its own, so a normal RIFE job isn't slowed down by this fix.

**New: RIFE now also skips held/duplicate frames instead of wasting time on them.** Same research pass as the scene-cut fix above turned up a second real improvement, also from Flowframes: when two frames right next to each other already look essentially identical (common in 2D animation's "held" drawings, or certain duplicate-frame sources), there's no real motion for RIFE to interpolate, so it now just duplicates one of them instead of running the slower AI blend — saving real time for free. It's tuned to be very conservative on purpose: ordinary camera grain in live-action footage is enough on its own to tell two frames apart, so this shouldn't affect your typical movie conversions at all, and if it's ever unsure, it interpolates normally rather than guessing.

**New: a standalone tool to convert DVD-era VobSub subtitles into Blu-ray-legal PGS subtitles.** Text/SRT subtitles already get converted automatically for disc output; VobSub (the old bitmap-based DVD subtitle format) was silently dropped before now. A user (Steve) hit this and worked around it by hand with another program — this new tool automates the same kind of conversion properly, using a free, purpose-built tool (BDSup2Sub++) that converts the actual subtitle images directly, with no OCR/text-recognition step that could introduce errors. It's bundled with 3DECKER, so there's nothing extra to install. Find it on the Standalone Tools tab. One honest note: a full real-world conversion hasn't been tested against an actual VobSub file yet — the tool itself is verified working, but please report back if you run into any issue with a real file.

**Improved: "Limit Bitrate" now catches short, severe bursts, not just an overall-too-high movie.** A real investigation into a WiFi-streaming stutter report found a genuine gap: Limit Bitrate used to check the *whole movie's average* bitrate — which meant a short but severe burst (say, 17 seconds of an unusually demanding scene) could get completely diluted into a normal-looking average across a 100+ minute movie and never trigger the cap at all, even though that one burst was real enough to overwhelm a streaming connection trying to keep up with it live. It now checks the real *peak*, second by second, throughout the file — so a short severe burst gets caught and capped even if the rest of the movie looks perfectly fine on average, while everything else stays untouched at full quality. Also switched the actual re-encode method to one that was real-world tested and measured ~37% smaller/better quality on the easy, non-bursty parts of a movie compared to the old method, while still reliably bringing down the parts that actually needed it.

**Improved: the 3D Blu-ray MVC settings now grey out properly when turned off.** decker asked for a full review of this whole section to check for confusing overlap — turns out every setting there has a genuine, distinct reason to exist (nothing was actually duplicated), but several of them stayed fully clickable even with "3D Blu-ray MVC Output" set to Off, where none of them do anything. Now the whole group greys out together when it's off, and comes back correctly when you turn it on — just a clarity fix, nothing was removed or renamed.

**New: the 3D Blu-ray ISO-to-MKV step (above) can now run automatically as part of the main conversion.** Instead of always doing it as a separate manual step afterward, there's now a checkbox — "Also build a real MVC .mkv via MakeMKV" — right next to the 3D Blu-ray MVC settings. Turn it on and, once your conversion finishes building the `.iso`, it automatically hands that off to MakeMKV to produce the real `.mkv` too, all in one job. This gives you a real choice of how far you want one job to go: stop at the plain 3D file, stop at the ISO, or go all the way to a real MVC `.mkv` automatically. Only available when MVC Output Type is set to ISO.

**New: a standalone tool to turn a 3D Blu-ray ISO into a real MVC `.mkv` using MakeMKV.** Follow-up to yesterday's direct-`.mkv` fix — it turned out not to actually work on a real 3D TV when a user (Steve) tested it, even though every software check looked correct. Rather than keep chasing that, decker and Steve worked out a better approach: 3DECKER's `.iso`/disc-folder output is already proven reliable on real hardware, so this new tool automates MakeMKV (a separate, real disc-ripping program many users already own and license) to turn that already-working ISO into a `.mkv` file, the same way MakeMKV always has — instead of 3DECKER trying to build that file structure itself. Requires your own MakeMKV install and license; 3DECKER doesn't include it. Automatically finds the real movie among any bonus/trailer titles on the disc, so you don't have to guess which file is the right one. Find it on the Standalone Tools tab.

**Fixed: "Limit Bitrate" could silently strip Dolby Vision from a file.** A real, found-and-confirmed bug: if a conversion's finished file came out bigger than your configured bitrate limit, the automatic re-encode that trims it back down had no idea Dolby Vision existed — it quietly produced a file with the HDR/DV grade completely gone, no warning, no error. This mostly affected unusually demanding sources (very dark, grainy, high-detail footage can legitimately need more bits than typical content at the same quality setting) that were more likely to actually trigger the bitrate cap in the first place. Fixed: the Dolby Vision data is now automatically put back after that re-encode, the same reliable method already used elsewhere in the app for this — confirmed with a real, clean test: Dolby Vision survives the round trip intact, frame-for-frame. If you use both "Preserve Dolby Vision" and "Limit Bitrate" together, and a past conversion came out larger than your limit, it may be worth checking whether that one lost its HDR grade.

---

## Update — October 2, 2026

**Fixed: direct `.mkv` 3D Blu-ray/MVC output didn't automatically switch a real 3D TV into 3D mode.** A user (Steve) found that a file ripped manually from one of 3DECKER's own `.iso` outputs triggered his Samsung 3D TV's 3D mode correctly, but the same movie produced directly as an `.mkv` file did not. Traced to a real, specific gap: a true 3D/MVC file needs to carry a particular piece of technical information in its own metadata that formally says "this video track actually contains two separate synchronized views" — without it, a 3D-aware TV has no way to know to switch modes, even though the actual 3D video data is otherwise completely fine. That information was never being written for direct `.mkv` output. Built new code that adds it correctly, verified carefully against a real, known-working reference file byte by byte. This still needs a final confirmation on Steve's actual TV before it's considered fully closed, but every software check (file structure, frame count, playback) comes back clean.

**Simplified: the two "3D Blu-ray MVC" checkboxes on the Processor tab are now one clear choice.** A user (Steve) pointed out that having several separately-labeled options that do very similar things makes it harder to know which one to pick. He was right — "Convert to 3D Blu-ray MVC after conversion" and "Direct to 3D Blu-ray MVC (single pass, no intermediate file)" were two separate checkboxes stacked together, with nothing stopping you from checking both even though they're really alternative choices, not two different features. They're now one dropdown — "3D Blu-ray MVC Output" — with three clear options: Off, Alongside SBS/TB output (today's first checkbox), or Single-pass only (today's second checkbox). Nothing about what either mode actually does has changed, just how you pick between them. If you've saved a preset or config with the old checkboxes, it's automatically carried over to the new choice the first time you open it — nothing to redo.

**Fixed: a real, long-reported stutter — "roughly once a second" — in 3D Blu-ray/MVC output.** A user (Steve) had been hitting this across several different movies, in multiple players (SyLC 3D Player, VLC, a Zidoo box, an LG/Vero5), and had already proven it wasn't his setup by muxing the same source manually, which came out perfectly smooth. This took a long, genuine investigation — bitrate, keyframe spacing, and several other real leads were tried and ruled out one at a time — before finding the actual cause: a step deep in how the video gets handed off to the 3D encoder was quietly asking for a frame-rate "fix-up" it never actually needed, which very slightly duplicated or dropped frames once every second or so. That step no longer does that unnecessary extra work. Confirmed fixed two separate ways: a clean side-by-side test file where one version had the bug and one didn't (decker could immediately tell which was which just by watching), and Steve independently confirming the real fix "looks alright" on his own hardware. If you've had stuttering 3D Blu-ray/MVC output before now, this should be resolved — worth redoing an affected conversion.

**Fixed: a second, separate cause of the same kind of stutter in plain `.mkv` 3D Blu-ray output specifically.** While chasing the bug above, a different real defect was found and fixed in the disc-authoring tool's own file-writing step for this one output type — it was writing slightly wrong timing information into the file, in a repeating pattern that lined up with the same "once a second" symptom. Switched that output type to use a different, already-proven-reliable path for building the file instead. Re-confirmed on real 3D hardware (Steve again) that this didn't bring back an older, unrelated picture-corruption bug from a previous fix — it didn't.

**New: a warning if you accidentally reinject Dolby Vision from the wrong release of a movie.** decker hit this directly — the "Retroactive HDR/DV Reinjection" tool produced a badly wrong-colored (blue/pink/green) result, which turned out to be caused by pointing it at a different version/release of the same movie than the one that was actually converted, not a bug in the conversion itself. Dolby Vision's color data is tied precisely to one specific release's picture — using even a very similar-looking different release can produce exactly this kind of severe color corruption. The tool now checks for this automatically (using its own job history) and shows a clear warning naming both files if it looks like a mismatch, so you catch it before it happens instead of after. It only warns, it never blocks you, in case you really do mean to mix releases on purpose.

---

## Update — October 1, 2026

**New: a second, separate fix for 3D depth "flickering" — this one for mid-scene flicker, not just scene-cut jumps.** After the Cut Transition Smoothing fix above, a user found their footage was still flickering even with it turned on, specifically when using the "sod_v1" Convergence Plane mode. Traced this down to a real, distinct cause: that mode picks which part of the picture counts as "the main subject" completely fresh every single frame, with no memory of what it picked a moment ago. On real, busy footage where two different things in the frame are both borderline candidates for "the subject," the app's pick can flip back and forth between them many times within a single, uncut shot — something Cut Transition Smoothing can't catch, since that only smooths things out at actual scene cuts, not ongoing flicker within one continuous shot. There's now a new "Subject Lock" setting (off by default) that requires a new candidate to clearly win for a few frames in a row before the app actually switches to it, instead of re-deciding every single frame — confirmed in testing to fully eliminate this specific kind of flicker. Only matters if you use the "sod_v1" Convergence Plane mode; off by default, so nothing changes unless you turn it on.

**Fixed: "Direct to 3D Blu-ray MVC" showed no progress at all for the longest part of the job, looking like it had frozen.** The status bar would show real progress while generating the 3D depth, then just sit there with no detail once it moved on to actually building the 3D Blu-ray video and disc file — on a real movie, that step can take many minutes, so it genuinely looked hung. Root cause: the app was switching to that step's status label only *after* the real work behind it had already finished, so the entire wait was hiding silently behind the previous step's already-complete progress bar. Fixed, and while fixing it, also split this step into its real separate parts, each with its own live frame count, elapsed time, and time-remaining estimate, the same detail every other step already shows. This is purely a visual fix — your actual converted file is completely unaffected either way.

**Fixed: converting an HDR movie could look frozen for many minutes with zero progress shown.** Same root cause as the fix just above, in a different spot — if you have "Convert HDR to SDR" turned on, the app does a full extra pass over your entire movie to flatten it from HDR to SDR before the actual 3D conversion even begins. That pass used to show absolutely nothing while it ran — no percent, no time remaining, nothing — hiding silently behind whatever step was already on screen. On a real 4K HDR movie, this pass alone can take many minutes, so it looked exactly like the app had hung. Now it gets its own clearly labeled step with real, live progress and a time estimate, the same as every other step. Purely a visual fix — your actual converted file is unaffected either way.

---

## Update — September 30, 2026

**Fixed: "Limit Bitrate" could make a file BIGGER instead of capping it — the opposite of what it's supposed to do.** A real user hit this: a movie that normally comes out around 20 GB ballooned to 52.78 GB with Limit Bitrate turned on at 60 Mbps — bigger than leaving it off, and even bigger than the 60 Mbps limit itself. Real, confirmed cause: the way your graphics card's encoder combines "aim for this quality" with "but stay under this size" doesn't actually work as a ceiling the way it's supposed to — it was pushing the file size up *toward* the limit even on movies that never needed anywhere near that much data in the first place. Completely rebuilt how this feature works: your movie now always encodes normally first, at full quality, exactly like before this feature existed. Only *after* it's finished does the app check the real resulting file size — and only if it's actually over your limit does it re-encode to bring it down. If your movie was never going to be too big in the first place (the normal case), nothing extra happens at all, and quality is completely unaffected. This can no longer make a file bigger than leaving Limit Bitrate off. If you turned this on for any recent conversion, it's worth checking whether that file came out unexpectedly large — you may want to redo it now that this is fixed.

**Fixed: 3D Blu-ray audio tracks silently missing when checked in MakeMKV.** A real, long-running mystery reported by a user (Steve) — his converted movies played fine on his actual 3D TV/player, but MakeMKV showed no audio track at all, with no error. Tracked this all the way down using a genuine, original commercial 3D Blu-ray disc as a direct comparison: everything about how our discs *labeled* the audio track was actually correct — it was one very specific, invisible technical detail in how the audio data itself gets packaged that differed from a real disc, something no normal inspection would catch. Fixed across all three of the tools that build 3D Blu-ray discs (the main 2D-to-3D-to-MVC conversion, the single-pass Direct-to-MVC option, and the 3D Blu-ray Import tool) — confirmed fixed by rebuilding a real disc and watching the audio track finally appear correctly in MakeMKV. If you or anyone you've shared discs with has run into "the video's there but there's no audio" on a 3DECKER-built 3D Blu-ray, this should be resolved now.

**Updated: the built-in disc-authoring tool (tsMuxeR) switched to a newer, actively-maintained version.** The version bundled since this feature launched was recently archived by its own developer (no more updates, ever). Switched to a different, actively-maintained version of the same tool that a real user was already using successfully. Double-checked that every single feature 3DECKER relies on still works exactly the same with the new version, and fixed one small leftover cosmetic issue (a subtitle-centering option the new version no longer recognizes, which only ever showed up as a harmless line in a log file, never as an actual visual problem).

**New: 3D Blu-ray discs now respect the real speed limit of a physical Blu-ray drive.** While testing the tsMuxeR update above, decker found that the new version warns about something the old one never did: a real Blu-ray drive can only read data at a fixed maximum speed (48 Mbit/s), and a disc that asks to be read faster than that can stutter or refuse to play on an actual standalone Blu-ray player, even though it plays perfectly fine from a hard drive or in MakeMKV. Tested this thoroughly with real encodes — ordinary movies never come close to the limit, but especially demanding scenes occasionally can. Every 3D Blu-ray disc, folder, or ISO 3DECKER builds now automatically paces itself to stay within that real hardware limit, with no setting to turn on and nothing you need to do — this can only help standalone hardware player compatibility, and testing found no downside to it.

**Improved: job logs for 3D Blu-ray/MVC conversions now record the real, exact commands used to build the disc.** Before this, the saved log only showed iw3's own settings — everything that happened afterward (the actual video/audio muxing into the final disc or MKV) was invisible, making it much harder to track down a real problem. The log now records the real command for every step, in a form you could literally copy and run yourself if needed.

**Fixed: 3D Blu-ray conversions could produce an `.mkv` file with doubled, overlapping video on real 3D TVs and players.** Another real, hands-on-confirmed fix, in both "Direct to 3D Blu-ray MVC" and the regular two-stage "Convert to 3D Blu-ray MVC" tool (checked directly after finding the first one — same underlying bug, same fix needed in both places). The picture would switch into 3D mode correctly but show the same scene doubled and glued together wrong. Traced to a genuine gap: `.mkv` output was the only one of the app's 3D Blu-ray output options that didn't use the same disc-authoring tool (tsMuxeR) the reliable ISO option already uses — it was combining the two eyes a different way instead. Switched both to use the exact same, proven approach as the ISO output. Confirmed fixed on real hardware (a Zidoo 3D player) by the same user who first reported the missing-audio bug above. One small, honest trade-off: `.mkv` output now follows the same real Blu-ray audio/subtitle rules the ISO output always has (a rare TrueHD track gets converted to AC-3, and the old DVD-era VobSub subtitle format isn't carried over) — every other format is unaffected. If you've used either MVC option with `.mkv` output before today and noticed a broken/doubled picture, this should be resolved now — worth redoing that conversion.

**Fixed: the app could quietly forget which Preset you had loaded after a restart.** A real user (Steve) suspected this was causing some of his own inconsistent results while testing today's other fixes — a sharp catch. Turned out to be real: every time 3DECKER started up, it silently reset the Preset box back to blank and loaded your general last-used settings instead of whichever named Preset you'd actually been using — even if you'd loaded one right before closing the app. Now it remembers the last Preset you explicitly loaded or saved, and automatically re-applies that exact Preset's own settings the next time you open 3DECKER — no need to reload it by hand every time. If a remembered Preset ever gets deleted, it safely falls back to the normal startup behavior instead of causing any problem.

**Fixed: new tool updates weren't actually reaching everyone.** A good catch from a direct question: when the disc-authoring tool (tsMuxeR), the video encoder (FRIM), ffmpeg, or MKVToolNix get a real update pushed to the project, were new and existing users actually getting it? Turned out — not reliably. A brand-new install never got the disc-authoring/video-encoder tools at all (you'd have had to install them by hand the first time you used any 3D Blu-ray feature). An existing install clicking "Install Update Now" already tried to update those same tools, but silently did nothing if you already had any version of them — even a very old one. And neither of the update options ever touched ffmpeg or MKVToolNix for an existing install at all. All of this is fixed now: every one of these four tools is checked against its real, current version every time you install or update, and gets refreshed automatically if it's missing or out of date — a new install and an existing, updated install now end up with the exact same, current toolset.

**Fixed: TrueHD and Dolby Digital Plus audio tracks were being downgraded for 3D Blu-ray output even though they didn't need to be.** A deeper look traced the original reason for this down to a real mistake made a while back — the disc-authoring tool was never actually refusing these audio formats, the code was just asking for them the wrong way. For a plain `.mkv` output, both TrueHD and Dolby Digital Plus now come through completely untouched, at full original quality. For real 3D Blu-ray disc output (ISO/BD Folder), TrueHD now also stays at full quality (paired with a small required compatibility track, the same way genuine commercial Blu-ray discs do it) — Dolby Digital Plus is the one real exception that still gets converted there, because of a genuine technical requirement a real Blu-ray disc has for this specific audio format that there's currently no way around.

**New: an advanced option to keep Dolby Digital Plus audio at full quality on 3D Blu-ray disc output too, if you want it.** Following up on the fix above — real-world research found that while the still-required downgrade is the safe choice (some real 3D Blu-ray players lose the audio entirely without it), the disc-authoring tool itself doesn't actually refuse the full-quality version either. So there's now a clearly-labeled advanced checkbox, off by default, letting you choose to keep the original audio quality anyway if you've confirmed your own player handles it.

**New: an adjustable setting to smooth out sudden "jumps" in 3D depth at scene cuts.** A real user reported the 3D effect visibly jumping roughly every 5 seconds in a movie trailer conversion. Traced this down with a real side-by-side test: two settings — Auto-Divergence "cuts" mode and Hold Steady Per Scene — are both deliberately designed to snap the 3D depth to a new value the instant a scene changes, which works great on normal movies but becomes very noticeable on fast-cut content like trailers, where cuts happen constantly. There's now a new "Cut Transition Smoothing" setting (off by default, so nothing changes unless you turn it on) that eases that snap into a smooth transition over a few frames instead of an instant jump, for both of the settings involved.

**New: a "Fill Screen" option for 3D Blu-ray output, as an alternative to leaving black bars.** If your source video has black bars (from a widescreen movie on a standard frame, for example), the app already had a way to crop those bars off automatically. Until now, though, the picture still got padded back out with black bars afterward, since the final 3D Blu-ray frame is always a fixed size. There's now a second choice: "Fill Screen" stretches the picture to completely fill the frame with no black bars left at all — worth knowing up front that stretching does distort the picture's true proportions a little (how much depends on your source), so "Fit Screen" (keeping the correct proportions, the existing default) is still the recommended choice for most people. Off by default — your existing results are unaffected either way.

**New: 3D Blu-ray discs now respect the real speed limit of a physical Blu-ray drive.** While testing the tsMuxeR update above, decker found that the new version warns about something the old one never did: a real Blu-ray drive can only read data at a fixed maximum speed (48 Mbit/s), and a disc that asks to be read faster than that can stutter or refuse to play on an actual standalone Blu-ray player, even though it plays perfectly fine from a hard drive or in MakeMKV. Tested this thoroughly with real encodes — ordinary movies never come close to the limit, but especially demanding scenes occasionally can. Every 3D Blu-ray disc, folder, or ISO 3DECKER builds now automatically paces itself to stay within that real hardware limit, with no setting to turn on and nothing you need to do — this can only help standalone hardware player compatibility, and testing found no downside to it.

**Updated: the built-in video tools (ffmpeg and the disc-muxing tool MKVToolNix) brought up to their current versions.** These are the two programs running quietly behind the scenes for almost everything video-related — converting, trimming, HDR/Dolby Vision handling, and building disc-style output. Both had drifted behind what a brand-new install would already get. Before swapping anything, every risky spot that depends on exact behavior (trimming a clip to the right start/end point, Dolby Vision and HDR10+ handling, HDR-to-SDR conversion, GPU-accelerated encoding, and disc muxing) was tested side-by-side on the old and new versions and came back identical or better. Nothing to do on your end — this should be invisible unless something was already broken, in which case it may now work better.

## Update — September 28, 2026 (7)

**New: "Analyze Source" button — see your source movie's real resolution, codec, and bitrate before picking your own encoding settings.** Sits right next to Quick Preview. Click it and it shows you real, measured facts about whatever's in Input: resolution, video codec, how long it is, and its actual average bitrate — useful as a reference point when deciding on a CRF or Limit Bitrate setting of your own, instead of guessing. It'll also try to show you the exact CRF the source was originally encoded with, but that only works sometimes — it's only readable when the source was made with the free x264/x265 encoders, which leave that info behind; most commercial Blu-ray and streaming releases use a different, private encoder that doesn't, so seeing "not available" there is normal, not a bug.

## Update — September 28, 2026 (6)

**Fixed: "Direct to 3D Blu-ray MVC" (the single-pass option) could fail with "already exists and is not empty" the very first time you used it.** A real user hit this: the conversion ran fine, but the final step failed trying to save into their whole Output folder (which of course already had other movies in it) instead of creating its own properly named file inside that folder. The cause: this single-pass option skips a step every other part of the app already does automatically — turning your chosen Output folder plus the movie's own settings into one real, uniquely named file (or BD Folder) before saving. Fixed so it now builds that real per-movie name first, exactly like the rest of the app does. If you hit this error before, "Direct to 3D Blu-ray MVC" should now save correctly into your existing Output folder without conflicting with anything already there.

## Update — September 28, 2026 (5)

**Fixed: "BD Folder" output could fail with a confusing error on certain movies, depending on the settings used.** A real user hit this on a movie converted with Foreground Scale set to 0 — the job finished the video fine, but the final step (turning it into a real 3D Blu-ray folder) failed with an error about the output needing to be a disc image, video file, or folder, even though a folder was exactly what was being made. The cause: some of this app's own settings get written into the output filename (for your own reference), and one of them can include a decimal point — the part of the code that decides "is this a file or a folder" was getting confused by that decimal point, mistaking it for a file extension. Fixed so it correctly recognizes a folder destination no matter what's in the filename. If you hit this before, this exact conversion should now complete the BD Folder step successfully.

## Update — September 28, 2026 (4)

**New: an optional way to stop a dark or grainy movie from producing a much bigger file than expected.** A real user reported a 3D conversion that came out nearly double the size of the source, even though nothing else about the settings was unusual. The cause: your GPU's video encoder (NVENC) normally targets a fixed quality level with no upper limit on file size — most movies handle that fine, but a dark, grainy movie can genuinely need twice the data (or more) to hit the same quality level as a clean, bright one, since there's more fine detail/noise to preserve every single frame. This isn't a bug in the sense of something being broken — the encoder is doing exactly what it's told — but there was no way to put a ceiling on it before. New "Limit Bitrate" checkbox (next to Bitrate, shown when using hevc_nvenc/h264_nvenc): turn it on to cap the file size while still keeping the same quality target on easier scenes — only the hardest, grainiest moments get capped instead of ballooning the whole file. Off by default; every existing conversion setup keeps working exactly as before unless you turn this on.

## Update — September 28, 2026 (3)

**Fixed: a fresh install on a newer NVIDIA graphics card (RTX 50-series) could fail to auto-detect the right setup, needing a manual workaround to install correctly.** A real user with a new GPU found the installer couldn't find a file it needed to detect their graphics card during a truly fresh, from-scratch install — it only showed up after a later step that hadn't run yet. Fixed by reordering the setup steps so the detection step runs after the file it needs actually exists. If you hit this before and manually added `-TorchVariant cu130` to work around it, that's no longer necessary — auto-detect should work correctly on a fresh install now.

## Update — September 28, 2026 (2)

**Fixed: a real, if hard-to-describe, picture problem specific to 3DECKER's own direct "Plain MKV"/"Bare M2TS" output — found by directly comparing it against a real user's independently-confirmed-working file.** The user had a working recipe (rip 3DECKER's own disc image with the free tool MakeMKV, then combine with the original audio) that always played correctly, while asking 3DECKER to build the MKV directly on its own came out looking wrong — often described as a cropping issue. Tracked down a real, concrete difference: the video encoder this app uses (FRIM) tags each 3D frame's second-eye data with a marker that isn't an officially standard part of the video format. MakeMKV's own tool quietly cleans this up when it rips a disc; 3DECKER's own direct-to-MKV path never did. That stray marker is a plausible, real explanation for exactly the kind of picture misalignment reported. Fixed so 3DECKER's own direct output now matches the real, working file's structure exactly, confirmed byte-for-byte. The "3D Blu-ray ISO" and "BD Folder" options were never affected by this — this was specific to "Plain MKV" and "Bare M2TS" output.

## Update — September 28, 2026 (1)

**New: "BD Folder," a real fix for hardware that couldn't recognize the Bare M2TS option from yesterday as 3D.** Real-world testing the same day found that a bare M2TS clip — while technically valid Blu-ray-format video — isn't actually enough for most real 3D Blu-ray hardware to recognize as 3D at all. The real reason: a genuine 3D Blu-ray disc's left-eye/right-eye pairing isn't signaled by the video file itself — it's declared by the disc's own playlist file, which a bare single-file clip doesn't have. BD Folder is the real fix: the exact same real disc structure as the ISO option (including that playlist), just copied out as a plain folder of files instead of wrapped in a disc image — drop it straight onto a USB drive or NAS, no mounting or burning needed. Available anywhere "3D Blu-ray ISO" already was (the main conversion's MVC options, the standalone "SBS to 3D Blu-ray MVC" tool, and "Direct to 3D Blu-ray MVC"). The Bare M2TS option from yesterday is still there for a player that specifically wants a bare clip, but BD Folder is now the recommended choice for hardware that can't use a disc image directly.

**Fixed: a real, if rare, bug where the very last moment of a "Plain MKV" or "Lossless MVC .mkv" 3D file could lose its 3D for that one frame.** Found while double-checking an earlier open question about this feature. The right-eye picture for the movie's true final frame could get silently dropped during muxing — every other frame in the whole movie was unaffected. Fixed so the last frame's 3D comes through correctly too.

## Update — September 27, 2026 (4)

**Solved: the mystery of MVC movies playing "doubled" on a real 3D TV (from September 26).** Working with the same real user who reported it, tracked this down to something structural rather than a bug in the video itself: real standalone 3D Blu-ray hardware generally can't recognize MVC 3D content when it's packaged in a plain .mkv file, no matter how correctly it's built inside — that class of hardware is built to expect a real Blu-ray disc structure specifically. The good news: the same user found that his actual 3D Blu-ray disc image (.iso) DOES play correctly on his TV, which pointed straight at the real fix.

**New: a third MVC output option, "Bare M2TS clip," for hardware that plays a 3D Blu-ray disc image but not a plain .mkv.** Available anywhere you could already choose "3D Blu-ray ISO" or "Plain MKV" (the main conversion's MVC options, the standalone "SBS to 3D Blu-ray MVC" tool, and "Direct to 3D Blu-ray MVC"). This writes the exact same real, Blu-ray-legal video as the ISO option, but as one plain file with no disc structure around it — meant for a standalone player, streaming box, or NAS that needs a genuine Blu-ray-style video stream but can't or won't mount or burn a disc image (for example, playing directly off a USB drive). Update from the next day: real-world testing showed this option isn't actually recognized as 3D by most real hardware after all — see "BD Folder" above for the real fix.

## Update — September 27, 2026 (3)

**Fixed: on a native 4K HDR source, the GPU could sit almost idle while the CPU maxed out.** A real user with a top-tier GPU and CPU found their GPU barely being used at all. The cause: the "HWAccel" setting (which controls whether your GPU or your CPU reads the video file) defaulted to CPU-only, even when a real, supported GPU was detected — so a heavy 4K HDR source was fully decoded on the CPU before the GPU ever got a frame to work on. It now automatically picks your GPU by default, matching what this app's own tooltip already recommended. Also clarified: "Depth Batch Size" has nothing to do with this — it only affects how many already-loaded frames get processed together, not how fast the video gets read in the first place.

**Fixed: the Start button could silently do nothing, sometimes taking 5+ clicks before a job actually began.** Root cause: a real one-time setup step that runs when you click Start could fail silently (most likely on very new graphics cards) with zero visible sign anything went wrong — so nothing appeared to happen, and clicking again just kept retrying the same failing step until it happened to succeed. Now, if that step ever fails, you'll see a real, clear error message explaining what happened instead of a mysteriously unresponsive button.

**Fixed: the standalone "SBS to 3D Blu-ray MVC" tool could fail with a confusing error after a previous attempt was cancelled or crashed.** A leftover file from an earlier failed attempt could block a fresh retry from starting, producing a technical-sounding error that gave no clue what was actually wrong. Now automatically cleans up any leftover files from a previous attempt before starting a new one.

## Update — September 27, 2026 (2)

**Fixed: if the app failed to start up, it failed completely silently — no error, no popup, nothing.** A real user hit this tracking down a missing dependency for the "face_detect" convergence option and had almost nothing to go on. Now, if the app ever fails to start for any reason, you'll get a real, plain error popup explaining what happened, plus a log file with the full details — covering all four of this app's windows (main, waifu2x, desktop, and player), not just one.

**Fixed: the "face_detect" convergence option could silently stop working because of a broken OpenCV update.** The same user found that a specific version of one of this app's dependencies (OpenCV) quietly ships without the face-detection data file it needs, even though it installs without any error. Pinned to a version confirmed to work correctly, and the error message (if it ever happens again) now explains the real problem and the real fix instead of a generic "reinstall it" message that wouldn't actually have helped.

## Update — September 27, 2026 (1)

**Fixed: "Direct to 3D Blu-ray MVC" could crash right at the start of a real job with "Broken pipe."** Tracked down using the real crash log sent in by a user: the actual cause was that this feature could receive video frames still sitting on the GPU instead of ready-to-use picture data, when the "Video Codec" setting was NVIDIA's own hardware encoder (this app's own recommended default) — a real, worthwhile speed optimization for regular conversions that this new single-pass MVC feature wasn't accounting for. Fixed so this feature always gets real, usable frame data regardless of which video codec is selected. Verified with a real conversion using the exact settings that crashed before — now completes and produces a valid, correctly-tagged 3D file.

## Update — September 26, 2026 (10)

**Investigating: some real converted MVC movies play with the picture doubled on screen (side-by-side or stacked), not real 3D.** A real user reported this on several real full-length movies played on an actual 3D TV. Ran extensive real testing to track it down: checked the raw video data byte-by-byte (correctly built), and rebuilt the exact same movie settings on several short real test clips — all of those came out completely correct. That means the bug isn't in the general settings or the usual code path; the leading real suspect now is something that only shows up over a full-length movie (90+ minutes), which a short test clip never reaches. Sent the user a short real test file built with their exact settings to try on their actual TV, to narrow this down further. Not resolved yet — this entry will be updated once the real cause is found.

**Fixed: when "Direct to 3D Blu-ray MVC" failed, the error message only said "Broken pipe" — now it shows the real reason.** A real crash on a real job showed a generic error with no useful detail. The underlying real error-reporting code already existed for one failure path but was missing from this one — fixed so any future failure here shows FRIM's/ffmpeg's actual real error text instead of a bare technical message. The original crash's real cause is still unknown; this fix means the next time it happens, the real answer will actually show up in the error dialog.

## Update — September 26, 2026 (9)

**Fixed: real MVC 3D Blu-ray files weren't telling players they were 3D at all.** A real user reported their TV played a converted MVC file flat/wrong ("like TAB") and that the file itself showed no 3D tag. Checked a Gemini AI suggestion sent in alongside the report against the actual code — most of its guesses didn't hold up, but one real gap was confirmed: the app's MVC files never told the container "this is a stereo 3D video." Fixed by tagging every MVC `.mkv` this app makes with the same real marker (`StereoMode`) that MakeMKV — the standard tool for ripping real 3D Blu-rays — already uses, so compatible players can recognize it properly. Verified the fix is really in the file with a real conversion. Important honesty note: this fixes a real, confirmed gap, but we don't yet know for certain it resolves that specific user's TV issue — some TVs and players simply can't play real dual-track MVC 3D at all, tag or no tag, so we're waiting on them to re-test.

## Update — September 26, 2026 (8)

**Fixed: "Direct to 3D Blu-ray MVC" was producing files with visibly wrong, washed-out color.** Caught immediately by testing on a real short clip before trusting the new feature: the video came out valid and playable, but colors were badly desaturated (autumn leaves showing white instead of orange) compared to the regular two-step MVC tool on the same clip. Root cause: a real, internal format mismatch specific to how this new single-pass mode reads video frames on the GPU — now fixed and confirmed pixel-for-pixel matching against the regular tool on the same source. If you tried "Direct to 3D Blu-ray MVC" before this update and the colors looked off, that's this bug — safe to use now.

## Update — September 26, 2026 (7)

**New: "Direct to 3D Blu-ray MVC" — a faster, single-pass way to get an MVC file, skipping the in-between step entirely.** Real idea relayed from a user, and checked against the actual code before building: today, making an MVC file is two steps — convert to a regular 3D video first, then a second pass turns that into the MVC file. This new checkbox (Post-Processing, next to "Convert to 3D Blu-ray MVC") does it in one continuous pass instead — nothing gets written to your drive in between, which means real time and real disk space saved for a movie you only ever want as an MVC file. Trade-off, stated plainly in its own tooltip: turning this on switches off Auto Resume, RIFE Frame Interpolation, and MVC Auto-crop for that job, since none of them have a finished file partway through to work from — if the job gets interrupted, the whole thing has to start over. HDR/Dolby Vision sources still need "Convert HDR to SDR" turned on first, same as the existing MVC option, and you'll get asked automatically if you forget. Off by default; use the existing two-step option if you want Auto Resume or RIFE available, or if you also want a separate flat 2D/3D copy alongside the MVC file.

## Update — September 26, 2026 (6)

**Improved: the "MVC (Blu-ray)" Stereo Format shortcut now offers all four real formats, not just Full SBS.** Direct follow-up to the shortcut added earlier today: what if the MVC you want is based on Half SBS, or Top/Bottom instead? Now there are four choices right in the dropdown — "MVC (Blu-ray, Full SBS)", "MVC (Blu-ray, Half SBS)", "MVC (Blu-ray, Full TB)", "MVC (Blu-ray, Half TB)" — pick the one matching the format you actually want, and it sets the real format plus checks "Convert to 3D Blu-ray MVC" for you, same as before, just for whichever of the four you pick.

## Update — September 26, 2026 (5)

**New: "MVC (Blu-ray)" is now a direct choice in the Stereo Format dropdown.** Real user question: can converting to 3D Blu-ray MVC be picked right from the main Stereo Format list, instead of only from its own checkbox further down the page? Picking it sets everything up for you in one click — the real format underneath becomes Full SBS (what MVC needs to work from) and "Convert to 3D Blu-ray MVC after conversion" gets checked automatically. Same end result as picking Full SBS and checking that box yourself, just faster to find.

**Fixed: converting an HDR movie straight to 3D Blu-ray MVC could run the entire conversion, then fail at the very last step.** A real user hit this: hours of conversion, then a failure message saying HDR isn't supported for 3D Blu-ray and needs converting to SDR first — a setting that was sitting right there the whole time, just easy to miss before starting. Now, if your source is HDR and you have "Convert to 3D Blu-ray MVC" checked without "Convert HDR/DV to SDR first," the app asks you before the job even starts: convert to SDR automatically and continue, or stop so you can adjust settings yourself. No more discovering the problem hours in.

## Update — September 26, 2026 (5)

**New: batch/folder conversions now give every movie its own separate log file, instead of one combined log for the whole run.** Requested directly: "i do batches or folder sometimes, so i will like to keep each log separate for each movie if possible." Before this, converting a whole folder of movies in one go only ever produced one shared log covering everything. Now, with "Write a Log File for This Job" checked, each movie in a batch gets its own real log next to its own output — same as converting one movie at a time already worked. (Still covers movies only for now, not a folder made up entirely of images.)

## Update — September 26, 2026 (3)

**Fixed: "Write a Log File for This Job" wasn't actually missing — it was landing in the wrong place.** Reported (and reproduced live with a fresh test conversion): the checkbox was on, but no `_log.txt` ever showed up next to the finished file. Root cause: when the output box is set to a folder (the normal way this app works — you pick a folder, and it builds the full descriptive filename itself), the log file was being saved one level up, outside that folder entirely, under a mangled name based on the folder itself instead of the real output file. It was being written the whole time, just somewhere nobody would think to look. Fixed so the log now always lands inside the real output folder, named after the real output file, right where you'd expect it.

## Update — September 26, 2026 (2)

**New: "Quick Convert" now covers four more real combinations — HDR/DV sources to 3D or to a Blu-ray disc, and an existing 3D video down to SDR.** Checked overnight, at request, against the real code rather than assumed: "An HDR / Dolby Vision video" → "A 3D video" now works (the main conversion already handles HDR/DV sources natively). "An existing 3D video" → "A regular SDR video" now works too (the SDR conversion tool doesn't care whether the video is flat or 3D-packed, so it works on both). "An HDR / Dolby Vision video" → "A real 3D Blu-ray disc (MVC)" now works as a genuine one-click link — real Blu-ray discs can't carry HDR at all, so this one automatically turns on both "Convert to 3D Blu-ray MVC" and "Convert HDR/DV to SDR first" for you, not just one. And "A flat 2D video" → "A regular SDR video" now gives its own honest explanation instead of a generic "no match" — an ordinary video is already SDR, so there's nothing to convert unless it's actually HDR.

## Update — September 26, 2026

**Fixed: "Quick Convert" was missing "a real disc → a real 3D Blu-ray disc (MVC)" as a direct match.** Found live: a real 3D Blu-ray disc's own video is already MVC — that's what 3D Blu-ray video actually is — so this combination already had a real answer (the same "Lossless 3D Blu-ray ISO" option as the "lossless disc copy" choice, no re-encode), it just wasn't wired up yet. Fixed.

## Update — September 25, 2026 (8)

**Reversed: "Hold Steady Per Scene" no longer requires Scene Detection to be turned on.** An earlier update this same day blocked this combination, believing it silently did nothing without Scene Detection. Real, direct pushback and a closer look at the actual code proved that framing wrong: without Scene Detection, this setting doesn't do nothing — it settles once, then keeps gently drifting the whole rest of the movie without ever snapping to a new value. With Scene Detection, it deliberately snaps to a fresh value at every detected cut instead. Both are real, legitimate looks, not one broken and one working — and the no-snap version can genuinely look smoother, especially paired with a large Flicker Reduction Buffer (which Scene Detection resets at every cut, working against a large Buffer's whole purpose). The block is gone; both combinations work again, and the tooltip now explains both real behaviors honestly instead of only describing one as correct.

## Update — September 25, 2026 (7)

**New: "Quick Convert" — a real shortcut for finding the right tool, at the top of Standalone Tools.** Real user idea: instead of hunting through a bunch of separate standalone tools, just pick what you have and what you want in one place. Now there's exactly that at the top of the Standalone Tools tab: two dropdowns ("I Have" / "I Want") and a "Take Me There" button. Pick a combination like "A flat 2D video" → "A 3D video," and it jumps you straight to the right tool, opens its settings, and scrolls it into view — you still pick your own file and press that tool's own Run button, this just gets you to the right place faster. Covers the most common conversions (2D→3D, 3D video→Blu-ray disc, real disc→3D video or a lossless copy, HDR→SDR); anything without a direct match gets an honest message instead of a guess.

## Update — September 25, 2026 (6)

**New: "SBS to 3D Blu-ray MVC" now has a real "Output Type" dropdown to pick between a full disc image and a plain MKV file.** Real user suggestion: "What if you opt to skip the ISO creation and straight to MVC?" That option already existed — saving to a ".mkv" file instead of ".iso" skips the whole disc-building step — but there was no visible way to choose it other than knowing to type that extension yourself. Now there's a real dropdown: "3D Blu-ray ISO" or "Plain MKV (direct MVC, no disc)." Picking a source file fills in the right extension automatically based on your choice, and switching the dropdown later updates an already-typed output path to match.

## Update — September 25, 2026 (5)

**New: "Write a Log File for This Job" now also records the real command line for the job, not just the settings list.** Requested directly: a way to see "what would be in a CLI" for a finished job, written into the log as a readable record — not an interactive command line, just a copy of the equivalent command. The log now includes a real "Command:" line right after the Settings: list, built from the exact same code already behind the "Copy Command" button, so the two can never disagree with each other.

## Update — September 25, 2026 (4)

**Fixed: subtitles positioned for real 3D viewing came out duplicated and overlapping on a real Blu-ray/MVC disc.** If a movie went through "Restore Audio & Subtitles" with Dual-Eye Subtitles turned on, then was later turned into a real 3D Blu-ray disc with "SBS to 3D Blu-ray MVC," the subtitles could show up doubled — the same line appearing twice, stacked on top of itself. Root cause: real Blu-ray discs can only hold picture-based subtitles, so text subtitles always get converted for that step — but that conversion was silently throwing away the special positioning (one copy for each eye) that Dual-Eye Subtitles adds, leaving two identical, unpositioned copies of every line behind. Fixed to properly collapse those back into one clean line before the disc-legal conversion happens — which is also the technically correct behavior, since a real 3D Blu-ray disc plays each eye as its own full picture and has no use for that packed-frame trick to begin with; every normal 3D movie's subtitles are just one flat track shown the same to both eyes. Movies without Dual-Eye Subtitles are completely unaffected.

## Update — September 25, 2026 (3)

**Fixed: "SBS to 3D Blu-ray MVC" could fail with "Unsupported codec A_EAC3" on a source using E-AC-3 (Dolby Digital Plus) audio.** A real job failed partway through with this error after successfully handling every subtitle track. Same underlying cause as an earlier TrueHD fix: this tool's bundled disc-authoring program can't read a specific kind of audio file (E-AC-3) once it's been pulled out on its own, even though it reads that same audio fine from inside a normal video file. E-AC-3 sources are now automatically converted to standard AC-3 instead (the same safe fallback already used for other uncommon audio types), so the job completes instead of failing outright.

## Update — September 25, 2026 (2)

**Fixed: the settings a video was made with could get silently lost after RIFE or Stereo Upscale.** Every finished video normally carries its own settings tucked inside the file (visible if you check its Properties/Details, or in the job log — see below) so you can always find out later exactly how it was made. Found a real gap: running a file through RIFE Frame Interpolation, or the Stereo Upscale tool, wiped that information out completely — the file that came out the other end had no record of its settings at all, even though the file right before that step did. Restore Audio & Subtitles and Sharpen were already carrying it through correctly. Fixed for RIFE and Stereo Upscale so the settings now survive the entire chain, however many of these tools you run one after another.

**New: "Write a Log File for This Job" now also records the actual settings used, not just file paths and progress.** Pointed out directly: the log file this option creates didn't say anything about which depth model, resolution, 3D strength, etc. actually made the file — just the input/output paths and a progress readout. The log now includes a plain settings list (one setting per line) right at the top, reusing this project's own already-proven settings tracker so it can never disagree with what's actually embedded in the file itself.

## Update — September 25, 2026

**Corrected: every "real MVC" option's tooltip actually plays as ordinary 2D in any normal player — they previously said they couldn't.** Real feedback from an end user pointed this out: an MVC file's base picture is a completely standard video track on its own, so any regular player just shows it as normal 2D, ignoring the extra 3D data it doesn't understand — the same reason a plain 2D Blu-ray player can still play a real 3D disc. Verified this directly rather than just taking it on faith: made a real MVC file from a real 3D Blu-ray disc, decoded 30 real seconds of it with a completely ordinary player engine, and confirmed a clean, correct picture the whole way through. Every tooltip touching a real-MVC output now says this clearly and names real devices that play the actual 3D side of it well, based on that same user's own experience: Kodi and its variants (OSMC, LibreELEC, including the newer Raspberry Pi 4/5 build), several Android streaming boxes, and some real hardware 3D Blu-ray/UHD players. Covers "3D Blu-ray Import"'s Lossless MVC .mkv, the main tab's "Convert to 3D Blu-ray MVC after conversion," and the standalone "SBS to 3D Blu-ray MVC" tool. The same end user added a real follow-up worth passing on: this single-file 2D+3D convenience is genuinely useful even for a homemade AI conversion (not just a real studio disc rip) — you still avoid keeping separate 2D and 3D copies of a movie you convert yourself, even though a homemade conversion obviously isn't the same as a genuine disc's own original quality. That honest distinction is now stated directly in the relevant tooltips too.

**New: "Write a Log File" now also covers Standalone Tools, not just the main conversion.** Reported directly: a log file didn't get created for a job that had gone through the main conversion, then RIFE, then Restore Audio & Subtitles. Turned out "Write a Log File for This Job" (Post-Processing section) was only ever built to cover the main conversion tab's own run — RIFE, Restore Audio & Subtitles, and every other tool on the Standalone Tools tab each run as their own separate program, and were never covered by any log option at all, no matter what was checked. There's now a matching "Write a Log File for Standalone Tool Runs" checkbox right next to the shared output box at the bottom of the Standalone Tools tab — turn it on and whichever tool you run there saves its own real output (including the exact reason for a failure) into a text file next to that tool's own output file, the same "_log.txt" naming the main conversion's own log option already uses. Off by default. Covers every Standalone Tool that produces its own file: Sharpen, 3D Blu-ray Import, Retroactive HDR/DV Reinjection, Add Subtitle Track, Add Audio Track, Restore All Audio Tracks, RIFE Interpolation, SBS to 3D Blu-ray MVC, Convert HDR/DV to SDR, Upscale with waifu2x, and Retroactively Tag MKV as 3D.

**Fixed: "Hold Steady Per Scene" could be checked on and silently do nothing, with no explanation.** Asked directly: "i have it checked on, but i assume it needs scene detection on?" Confirmed: yes — this setting learns where a scene cut happened from the same detection Scene Detect provides, and without it turned on too, it never gets that signal at all. It would just settle on one value near the start of the whole video and quietly never re-lock at a real scene change, even though the checkbox looked on and working. Starting a job with this combination is now blocked with a clear explanation instead of letting it silently do nothing, and the tooltip now says so directly too. Tested for real: converted a real 90-second clip spanning an actual scene change, and confirmed from the on-screen convergence value that it genuinely holds steady for several seconds at a time within a shot, then jumps to a new value exactly at the real cut — not before, not gradually.

## Update — September 24, 2026

**Improved: the "3D Blu-ray Import" Layout dropdown's tooltip now clearly explains what each option is actually for, from real questions asked while using it.** A few real "wait, what does this actually do" moments turned into real fixes to the explanations themselves: what "Lossless 3D Blu-ray ISO" is genuinely useful for if you already have a disc image (stripping bloat down to just the movie, adding chapters, turning a ripped folder into a proper ISO) and when it isn't worth running; a clear side-by-side of "Lossless 3D Blu-ray ISO" vs "Lossless MVC .mkv" so it's obvious which one fits your player/library; and a brand-new explanation for "MVC .mkv, Auto-crop applied" that had never had its own tooltip before — including the honest limitation that Auto-crop does nothing for an ordinary widescreen movie (the most common case), and what this option is still genuinely good for regardless (the only way to get a smaller real-MVC file, via a chosen Bitrate, instead of the fixed ~20-34 GB the Lossless options always produce). Also fixed a separate small overclaim: "Restore audio & subtitles" said every format including TrueHD stays lossless — true everywhere except the Lossless ISO option specifically, now called out clearly there too.

**Fixed: the progress bar for "MVC .mkv, Auto-crop applied" sat frozen the entire time, showing only "Importing 3D Blu-ray" with no real progress.** Reported directly while actually using the new one-pass feature. Tracked down to a real gap: this step reports its progress by watching the actual encoder's own live frame-by-frame output, but that watching code was accidentally never connected for this specific new feature — so the progress bar and status text had nothing to update from for the entire encode, which is the slowest part of the whole job. It's now correctly wired up the same proven way an older, related tool in this program already does it — a real, moving progress bar with a live frame count and elapsed time, not just a static message.

**New: "MVC Encoding Speed" option for "MVC .mkv, Auto-crop applied," so you can trade some quality for real speed.** Asked directly: "is it using gpu instead cpu... can we make it quicker?" Honest answer: no GPU is used here at all, by design — the only free 3D encoder available has a hardware mode that's broken on current graphics, and it was never able to use an NVIDIA GPU regardless, so this step has always run entirely on your CPU. What genuinely does help: a real quality/speed tradeoff setting that encoder itself offers, which this program simply never exposed before. There's now a "MVC Encoding Speed" dropdown next to Bitrate — Quality (slower, a bit better detail), Balanced (the encoder's own default), Fast, or Fastest (noticeably quicker, softer detail at the same Bitrate).

**Fixed: "Lossless 3D Blu-ray ISO" no longer produces broken audio on a disc with a TrueHD/Atmos soundtrack.** Reported directly, with a real test file: audio would either play back way too fast, sounding like chipmunks, or be completely silent if you switched to the other audio option. Tracked down to the real cause by actually decoding the produced file's audio, not just checking file info: the tool that builds the disc structure has a real, confirmed bug of its own where it corrupts TrueHD/Atmos audio (a common lossless format on 3D Blu-rays) while rebuilding a new disc from scratch — most of the actual sound data was getting silently dropped, which is exactly what produces sped-up, garbled playback. The video was never affected — this was audio-only. The fix uses that disc-building tool's own documented workaround for this exact situation: instead of trying to keep the full TrueHD/Atmos track (which it can't currently build correctly), it now automatically falls back to that track's other layer, a standard 384kbps 5.1 surround track — real, working audio instead of broken "lossless" audio. Worth knowing honestly: on a disc like this, you no longer get a byte-for-byte untouched copy of the TrueHD/Atmos track specifically — everything else about the disc (video, subtitles, and any non-TrueHD audio) stays exactly as before.

**Fixed: "3D Blu-ray Import" now finds your disc even when pointed at the folder a ripping tool asks you to choose, not just the disc folder itself.** Follow-up on an earlier report that "no Blu-ray 3D content found" even though the right folder genuinely existed. Tracked down using a real disc: most ripping tools (like Xreveal) don't put the disc's real files directly in the folder you pick — they create one more folder inside it, named after the movie, and put the real disc structure in there. This program was only looking at the folder you picked, and the folder one level inside or outside it — not one level further in — so it never found discs ripped that common way. It now also checks inside every folder found directly inside wherever you point it, so this works correctly no matter which of these folder levels you choose. Confirmed by reproducing the exact reported error message using a real disc's own real structure, then confirming it's gone after the fix.

**New: "3D Blu-ray Import" can now go straight from a disc to a cropped, real MVC .mkv file in one pass — no separate re-encode needed to remove black bars.** Asked directly: "can we do from iso import directly to mvc mkv so only one encode happens and including the auto-crop bars?" Until now, getting a black-bar-cropped MVC file meant two full passes — import losslessly first, then run the result back through the separate "SBS to 3D Blu-ray MVC" tool just to apply the crop. There's now a single new option, "MVC .mkv, Auto-crop applied (re-encode, one pass)," that does the whole thing in one real encoding pass: demux from the disc, apply the exact same crop detection the standalone tool already uses (same "top and bottom" / "all sides" choices), encode once to real MVC, then restore audio and subtitles — all in one go. A new Bitrate field (2–40, default 20) controls the quality of that one real encode; for the closest thing to lossless here, use the format's own maximum of 40. One honest correction made along the way: a real 3D Blu-ray/MVC frame is locked to a fixed size by spec, so on a genuinely widescreen movie, Auto-crop tightens the black bars but can't always guarantee they're completely gone — a flat (non-MVC) output doesn't have that limit. Like the other MVC features added recently, this hasn't been confirmed yet against a real disc and a real 3D-capable player — the existing two-pass path remains available if you hit any trouble with the new one-pass option.

**Improved: two "3D Blu-ray Import" error/output messages are now much more specific, from a real user's detailed test report.** Two real issues came up testing a genuine 3D Blu-ray disc: "Lossless 3D Blu-ray ISO" produced a file with video but no audio track (even though the disc clearly has one), and importing from a ripped folder (rather than a mounted disc image) refused with "no Blu-ray 3D content found" even though the right folder genuinely existed. Neither is fully solved yet — both need the actual failing disc/folder to pin down for certain, which isn't available to test against directly. What's fixed now: both situations report real, specific detail instead of a dead end — the Lossless ISO tool prints every audio/video/subtitle track it actually detected (so a missing track is now visible immediately instead of a silent surprise), and the "no 3D content found" refusal now lists exactly which folder locations it checked and why each one didn't match, making it much easier to tell whether the wrong folder was picked versus something is genuinely off. Honest note: if you hit either of these, the message you now see is exactly what's needed to get this properly fixed next.

**New: "Convert to 3D Blu-ray MVC after conversion" can now remove black bars, so a 3D player with no crop/zoom of its own still fills the whole screen.** Asked directly, after finding a 3D-capable player (SyLC 3D Player) that has no way to crop out black bars during playback. That has to be fixed when the file is built, not by the player — the standalone "SBS to 3D Blu-ray MVC" tool already had an "Auto-crop" option for exactly this; the newer one-click "Convert to MVC" checkbox never got it. It now has the same "Auto-crop (MVC)" option, right under the HDR/DV checkbox — pick "all sides" or "top and bottom only" and the bars are cut out before the 3D file is built, so any player shows a full picture with nothing left to crop. Off by default, matching the original tool. (Worth knowing: this MVC step was never a byte-for-byte lossless copy to begin with — it's always a real re-encode — so if you want the closest thing to lossless quality here, raise the Bitrate field to its maximum of 40, which is the format's own real ceiling.)

**New: "Write a Log File for This Job" — an optional text log saved right next to your output, so you can always check what happened with a specific conversion later.** Suggested directly: right now, once a job finishes, there's no way to look back and see exactly what happened during that run once the on-screen output has moved on or the program's been closed and reopened. Turn this on (Post-Processing section) and every job saves a plain text file next to its output — same name, with "_log" added — containing every stage, warning, and note from the whole run, including any post-processing steps like Upscale, RIFE, Restore Audio & Subtitles, or Convert to MVC. Off by default, and — since it works the same way every other setting here does — it's automatically remembered in your saved presets, no extra step needed for that part.

**Improved: the "Position subtitles in 3D (dual-eye)" restored subtitle track now has a real, readable name in your player's subtitle menu.** Asked directly: will it have a "3D" name tag on it? It didn't — checking turned up that it would've just shown up as a bare language name ("English"), impossible to tell apart from a regular subtitle track just by looking at the list. It's now named things like "English (3D)" so you can tell at a glance which one is the depth-positioned version.

**New: "Restore Audio & Subtitles from Source" can now bring subtitles back already positioned for real 3D, not just a flat copy.** Asked directly: "is there a way to restore them but converted in 3d already?" A flat subtitle looks fine on a regular screen, but on a real 3D display it lands exactly on the seam between your two eyes, tearing every line of text in half — this is the same problem the "Add Subtitle Track" tool's own "dual-eye" option already solved for a subtitle you add by hand; it just wasn't available for subtitles restored automatically after conversion. There's now a matching checkbox, "Position subtitles in 3D (dual-eye)," right under "Restore Audio & Subtitles from Source after conversion" — turn it on and every text subtitle track (most .srt/.ass sources) comes back split into two properly-positioned copies, one per eye, instead of flat. Off by default, and it only affects split-eye layouts (Half/Full SBS, Half/Full TB, Cross-Eyed) — a picture-based subtitle (PGS, common on some Blu-ray rips) or a non-split output (RGB-D, Anaglyph) is restored exactly as before either way.

**Fixed: a black command-window kept flashing open and closed throughout the "Convert to MVC" step — and the same fix has now been applied to every other Standalone Tool too.** Reported directly: "there was flashing the cmd window back and forth like opening and closing... the work got done, but that was distracting." This step runs many small background tasks in a row (pulling out each audio/subtitle track, preparing the video, the actual 3D encode, then combining everything) — each one was popping open its own brief window because that particular step runs as its own separate background program, which had never been told to stay hidden the way the rest of this program already is. Once fixed there, a check turned up the exact same gap in every other Standalone Tool that runs its own background programs (Retroactive HDR/DV Reinjection, Restore Audio & Subtitles, Restore All Audio Tracks, Sharpen, Add Subtitle Track, Add Audio Track, Upscale with waifu2x) — all fixed the same way now, so none of them should ever flash a window either. (The MVC step still takes a while regardless — that part is a real limit of the free 3D-video encoder involved, not something this fix changes.)

**New: "Convert to 3D Blu-ray MVC after conversion" can now automatically convert HDR/Dolby Vision sources to SDR first, so it no longer refuses your real movies.** A real 3D Blu-ray/MVC file physically can't carry HDR or Dolby Vision at all — the same limitation a real disc has — so running this on an HDR source (like most UHD Blu-ray rips) would correctly refuse with an error rather than produce a broken file. The separate standalone "SBS to 3D Blu-ray MVC" tool already had a "Convert HDR/DV to SDR" option for exactly this; the one-click main-conversion version never did. There's now a matching checkbox right under the MVC settings — turn it on and an HDR source gets automatically tone-mapped to SDR before the MVC step runs, instead of refusing. Off by default, since it only makes sense for an HDR source and the HDR grade is genuinely gone from that MVC file afterward (your regular converted output is never touched either way).

**Fixed: "Convert to MVC" (the .mkv output option) was silently dropping every text subtitle track — confirmed by a real user report with a screenshot.** After the previous fix made the tool's notes actually visible (see below), a user immediately hit real, useful proof of it working: a popup showing "subtitle track skipped: could not extract it" for both of their subtitle tracks. That pointed straight at the real cause — the video-editing tool this program relies on for the .mkv output didn't recognize the small temporary file type used to hold an extracted subtitle (while the equivalent one for audio worked fine, which is exactly why audio came through but subtitles didn't). Fixed by being explicit about the file type instead of letting it guess. Confirmed directly against a real test file before and after the fix.

**Changed: every Standalone Tool (Sharpen, RIFE, SBS to 3D Blu-ray MVC, Restore Audio, and the rest) now shares ONE output box at the bottom of the Standalone Tools tab, instead of each having its own.** Suggested by a user: since you can only run one of these tools at a time anyway, there's no need for a dozen separate output boxes cluttering up the tab. Whichever tool you run, its results now show up in the same place at the bottom — same "Clear" behavior as before, just one button instead of many.

**Fixed: the little output/log box inside each Standalone Tool (Sharpen, RIFE, SBS to 3D Blu-ray MVC, and the rest) could show leftover text from a previous session after restarting the program.** Suggested by a user: starting a new run already clears that box automatically (that part was already working), but reopening the app could still show whatever was left over from before you closed it, since those boxes get remembered the same way every other setting in the app does. There was already a manual "Clear All" button for this, built after an earlier report of a leftover file path showing up unexpectedly — this makes it automatic, so a fresh launch of the program always starts with a clean slate in every tool's output box, no manual clearing needed. Your remembered file paths and other real settings are untouched — only the run-output text itself resets.

**Fixed: "Convert to MVC" could finish with no error shown at all, even when a subtitle track quietly didn't make it into the final file.** Reported by a user: the conversion completed, audio came through fine, subtitles didn't, and there was no way to find out why — "no errors at all... there is no little window with messages in it." The step doing the real MVC work was actually keeping track of exactly what happened to every audio/subtitle track the whole time (converted, included as-is, or skipped and why) — that information just had nowhere to go once the job finished successfully, so it was being thrown away instead of shown. It now pops up in a message box right when the job finishes, listing the real reason for anything worth mentioning about your audio/subtitle tracks — so if a subtitle format genuinely can't be included, you'll see exactly why instead of just noticing it's missing afterward.

## Update — September 23, 2026

**Improved: "Convert to 3D Blu-ray MVC" now works with Half Side-by-Side and both Top-Bottom layouts too, not just Full Side-by-Side.** Follow-up on the option from earlier tonight — it originally always switched your Stereo Format to Full Side-by-Side the moment you turned MVC conversion on, since that gives the best possible quality. Turns out that was more restrictive than it needed to be: Half SBS, Full Top-Bottom, and Half Top-Bottom all genuinely work fine for MVC conversion too — you'll just get a lower-resolution result from the Half options, the same tradeoff as using them anywhere else in this program. It now only steps in and switches your Stereo Format automatically if you have something MVC genuinely can't use at all (like VR90 or Anaglyph) selected — your SBS/Top-Bottom choice is always respected now. (Separately: real 3D Blu-ray discs don't use "Frame Packing" at all — that's a different, simpler 3D delivery method mainly used for things like older 3D game consoles, not how an actual disc stores its video — so there's nothing to add there; it wouldn't apply either way.)

**New: "Convert to 3D Blu-ray MVC after conversion" — the main 2D-to-3D conversion can now finish the whole job on its own, real MVC file included, no separate step afterward.** Following directly from the new MVC .mkv option above, a user asked the obvious next question: can this become part of the regular conversion itself, instead of something you run by hand afterward? It now can — a new checkbox right next to "Restore Audio & Subtitles" does exactly that: once your main conversion (and audio/subtitle restore, if that's on too) finishes, it automatically runs the finished result through the same real MVC encoding, producing its own separate `_MVC.iso` or `_MVC.mkv` file (your choice) right alongside the normal output — nothing about your regular converted file changes. Since real MVC needs a full-resolution 3D frame to work from, checking this box automatically switches Stereo Format to Full Side-by-Side for you if something else was selected, so you can't accidentally end up with a lower-quality MVC file. As with both MVC features from earlier tonight: genuinely new, not yet confirmed end-to-end on a real conversion — the standalone "SBS to 3D Blu-ray MVC" tool remains available separately if you'd rather run this step by hand and check the result first.

**New: "SBS to 3D Blu-ray MVC" can now write a real MVC file directly, no disc image needed — the real "2D movie in, real 3D file out" path.** Requested by a user who put it plainly: the goal is taking an ordinary 2D movie and ending up with one real MKV-MVC file, with nothing else needed in between. Earlier tonight this program already learned to do that starting from an actual 3D Blu-ray disc (the new "Lossless MVC .mkv" option) — this closes the other half: now the tool that turns this program's own AI-converted 3D video into real MVC can also skip the disc-image step entirely and write straight to a plain `.mkv`. Just type an output filename ending in `.mkv` instead of `.iso` and it writes the real 3D video directly — no separate disc-authoring step, and (as a bonus) none of the audio/subtitle format restrictions a real Blu-ray disc has, since a plain file doesn't need them. As with the other new MVC option from earlier tonight: this is brand new and hasn't been confirmed yet in a real MVC-capable player — the existing ISO option remains the proven choice if you run into playback trouble.

**Improved: when "SBS to 3D Blu-ray MVC" fails at the actual 3D-encoding step, the error message now points at the real culprit instead of a confusing side effect.** That step works by piping video from one program (ffmpeg) directly into another (the disc-authoring encoder) — so if the encoder itself crashes, the first program just sees its output suddenly has nowhere to go and reports a generic "broken pipe," which is what used to get shown as the error — accurate, but unhelpful, since it points at the program that was actually working fine right up until the other one died. The message now always reports the encoder's own exit code too, which is a genuine clue toward the real cause even when the encoder itself printed nothing before crashing. This doesn't yet explain *why* one specific user's encoder crashed on their own clip — this is a diagnostics improvement, not a confirmed fix for that particular crash — but it means the next time anyone hits this, there's finally something concrete to go on instead of a dead end.

**Fixed: "SBS to 3D Blu-ray MVC" could fail completely, with no output at all, if the source's audio was in the TrueHD format.** Reported by a user on their own separate machine. The disc-authoring tool this program relies on for the final step turned out to flatly refuse a TrueHD audio track when it was handed on its own, separate from the rest of the file, even though that same tool has no trouble with TrueHD audio still sitting inside a normal video file — which meant the whole conversion failed at the very last step with nothing to show for it. TrueHD audio is now automatically converted to AC-3 (the same reliable format already used for any other audio type this program can't include as-is) instead, so this can no longer cause a hard failure — the tradeoff is that a TrueHD track specifically is no longer copied byte-for-byte untouched, matching how a couple of other rare audio formats already worked.

**Fixed: cancelling (or a crash/restart during) a 3D Blu-ray Import job could make a later retry with the same output name fail with a confusing "tsMuxeR demux failed" error.** When a job is cancelled, force-killed, or interrupted by a crash or restart, the large temporary files it had already extracted from the disc used to get left behind instead of being cleaned up — because the cleanup code that normally deletes them never gets a chance to run when a job is stopped that abruptly. If you then ran the tool again with the same output file name, it would reuse that same leftover, half-finished temp folder, which could make the next attempt run out of disk space or trip over a file that was still briefly locked from the previous run — a failure that had nothing to do with whatever settings you'd changed since, even though it could look that way. It now clears out that folder itself before starting a new attempt, and does a more thorough job cleaning up afterward too, so a cancelled run can never quietly poison a later one.

**New: "Lossless MVC .mkv" option for 3D Blu-ray Import — the real 3D video straight from your disc into a plain .mkv file, with audio, in one step, with zero quality loss.** Requested by a user who already knew exactly what they wanted: they were using this program's existing Lossless 3D Blu-ray ISO option, then separately re-ripping that ISO with another program (MakeMKV or CloneBD) just to get a real "MVC" file for their movie library — and because the ISO was missing its audio track (see the audio fix below), they then had to manually stitch the audio back on as a third step. This new option does the entire job in one go: point it at your disc or ISO, pick "Lossless MVC .mkv," and it writes out a single file with the real 3D video (byte-for-byte from the disc, no re-encoding, no quality lost) plus every audio and subtitle track, ready for a library or player built around real MVC files. One honest note: this is brand new and hasn't been tested yet against a real disc in a real 3D-capable player, since none was available while building it — the Lossless ISO option remains the proven, older choice if you run into any playback trouble with the new one.

**Fixed: expanding a tool's settings on the Standalone Tools tab (or any other collapsible section) could suddenly snap your horizontal scroll position back to the left, on a window too small to show everything at once.** Reported by a user who noticed it specifically on the Standalone Tools tab, which has the most collapsible tool sections of any tab. If your window isn't wide enough to show the full tab at once, you can scroll sideways to reach controls further along — but clicking any section open or closed used to instantly snap that scroll position back to the start, even though the section you just opened had nothing to do with where you'd scrolled to. You'd have to scroll all the way back over to find your place again. It now remembers exactly where you were and puts you right back there after the section opens or closes.

**Fixed: "SBS to 3D Blu-ray MVC" could silently leave a source's audio track out of the finished disc entirely, even though the source genuinely had one.** Reported by a different user. The tool figures out which audio/subtitle tracks a source file has by asking one of the two bundled disc tools (tsMuxeR) to identify them — which works well for its main job (reading an actual Blu-ray disc), but is narrower than it needs to be for an ordinary movie file: some everyday audio formats weren't recognized in that context at all, so the tool saw "no audio track," not "an audio track I don't support yet," and just left it out with no warning. It now asks ffmpeg (the same all-format engine used everywhere else in this program) to find the tracks instead, which reliably recognizes anything ffmpeg itself can play — closing the actual reported gap, and also making the audio/subtitle extraction step itself consistently line up with what was detected, instead of occasionally risking a mismatch between the two. Not yet confirmed against a real disc from the reporting user (no matching source file was available to test with directly) — confirmed instead through the program's own automated test suite; flagging that distinction here in case anyone still sees an audio gap after this update.

**Fixed: automatic RIFE frame smoothing (and the waifu2x upscale step) during a regular conversion could run dramatically slower than the same step run on its own, and use far more graphics card memory than it should.** Found from a real report: a movie's RIFE step was on track to take about 7 hours instead of its usual ~3, and Task Manager showed two separate copies of the program running on the graphics card at once. The cause: when RIFE or the waifu2x upscale step runs automatically as part of a regular conversion, the program was supposed to hand the graphics card fully over to that step once the main 3D conversion finished — but it was still holding onto its own AI models in graphics memory the whole time, so both the finished conversion and the new step were competing for space on the card at once. Once memory runs out, Windows falls back to a much slower method behind the scenes, which is exactly what caused the slowdown. It now properly lets go of that memory right before RIFE or waifu2x starts (and picks it back up afterward, for the next file if you're converting a batch) — nothing to turn on, this happens automatically. Note: this doesn't speed up a conversion that was already running when this fix was installed — it applies starting with your next one.

**Fixed: cancelling RIFE partway through made the "put Dolby Vision back" step silently disappear, with no explanation.** If you cancel RIFE (or it fails), there's no finished RIFE video for the Dolby Vision step to attach its picture data to — so it correctly skips that step and moves on to Restore Audio & Subtitles instead — but it never told you why, so it looked like the step just vanished. It now logs a plain message explaining that Dolby Vision re-attach was skipped because RIFE didn't finish.

**New: Auto 3D Strength's own settings (mode, min/max range, stability, debug overlay) are now saved into the output filename and file metadata, same as every other setting.** Previously only the plain "typical" 3D Strength number got recorded — if Auto 3D Strength was on, the file gave no indication its actual strength was varying scene-by-scene between your chosen min and max, so a renamed file lost that information. Now the filename and the file's embedded settings both show the full picture whenever Auto 3D Strength is on, and show nothing extra when it's off.

**New: Foreground Pop, Midground Pop, and Background Pop can each be collapsed/hidden independently.** These three used to always show all nine of their rows together inside the "Depth Pop" section, whether or not you were actually using all three. Each one is now its own small expandable/collapsible section (same click-to-expand style as Inpainting Settings), so if you only use one or two of them, you can collapse the ones you don't need out of the way instead of scrolling past all nine rows every time.

**New: "Hold Steady Per Scene" option for the automatic Convergence Plane modes (sod_v1 / Face Detect).** These modes already re-pick the screen position at every scene cut, but between cuts they can still visibly creep — someone shifting slightly, or a small camera pan — since they re-evaluate every single frame. Turning on this new checkbox makes it settle on one value shortly after each cut and hold it firmly, the way a real stereographer does, only easing to a new value mid-shot if the framing genuinely, persistently changes (like a push/pull reveal shot) — small wobbles never move it at all once it's on. Off by default, so nobody's existing setup or saved preset changes on its own — "Convergence Smoothing" still controls how quick vs. steady it is either way, just tuning a slightly different thing depending on whether this new checkbox is on.

**New: "Show Convergence on Video (debug)" for the automatic Convergence Plane modes.** Same idea as Auto 3D Strength's own "Show strength on video (debug)" — writes the actual screen-depth number being used into the corner of every frame (the opposite corner from Auto 3D Strength's own, so both can be on together without overlapping), so you can get real, readable numbers to compare instead of guessing from how a shot looks. Handy for confirming Hold Steady Per Scene is actually holding one value per shot, or comparing sod_v1 against face_detect on the same footage. Off by default — it's for testing, not for a real watch.

**New: "Convergence Bias" — Low/Medium/High labeled shortcuts for the Convergence value.** If you'd rather think in words than decimals, this new dropdown next to the Convergence value box fills in a sensible number for you: Low biases toward more pop-out, Medium is balanced, High biases toward more recede/depth. It's a one-time fill, not a live link — picking one just writes the number in, and you can still hand-edit the value box afterward same as always.

**Fixed: a real crash right at the start of conversion — "Error: ArgumentError, Invalid argument returned 22."** Found from a live user report. Video encoders need the picture's width and height to both be even numbers, and there was one specific situation this program didn't account for: if the finished frame's natural size already happened to fit within your "Output Size Limit" setting (so no resizing was needed), an odd width or height (which can come from AutoCrop, the IPD Offset setting, or just an unusual source video resolution) was never rounded to even before being handed to the encoder — which then refused to start recording at all, crashing immediately on the very first frame. It's now always rounded to an even number no matter what, so this can't happen regardless of why the odd number showed up.

**Fixed: the SAME crash above could also happen for a completely different reason — using "12-bit" output color depth together with an NVIDIA graphics card encoder (hevc_nvenc/h264_nvenc) crashed every single time, no exceptions.** Tracked down by actually reproducing the crash directly against a real movie file: the 12-bit picture format this program was sending to the graphics card's encoder isn't one it actually understands — the encoder needs it packaged slightly differently for 12-bit specifically (the same way it already needed 10-bit packaged differently, which already worked correctly). It's now converted to the format the graphics card encoder actually accepts, confirmed by successfully encoding a real frame from a real 4K Dolby Vision movie that was crashing 100% of the time before this fix.

**Fixed: a real bug in "Show Convergence on Video (debug)" (new earlier today) that could show the wrong number on the wrong frame, or worse.** Found live by the user, who isolated it by testing with the checkbox on vs. off. The inpainting-based conversion methods hold onto a few frames internally before handing them back, so the number this debug overlay was writing onto a given frame could belong to a different, earlier frame instead of the one actually on screen. It now tracks each frame's own real number all the way through, so the label always matches the actual frame, the same careful tracking Auto 3D Strength's own debug overlay already uses for this exact situation.

**Changed: "Convergence Bias" Low/High widened to 0.0/1.0 (were 0.25/0.75), for more range.**

**Fixed: the real, final cause of the "Invalid argument returned 22" crash — this program could build itself a file name that's too long for Windows to accept.** This is the same crash as the two "Fixed" entries just above — both of those were real bugs and are still fixed, but neither one turned out to be the actual cause for every case. This program automatically builds your output file's name from your input file name plus a short tag for every setting you have turned on, so the file itself always tells you what made it. With enough settings active at once (Auto 3D Strength, the debug overlays, Depth Pop, EMA smoothing, and others all add their own tag), that name can grow long enough to break a hard limit Windows itself puts on file names — and when that happens, the recording step fails immediately with a confusing, unrelated-looking error message that gave no hint the real problem was just the name being too long. Found by directly watching what Windows itself was doing, frame by frame, during a real crash. The file name now has a safe length limit: if your settings would make it too long, the settings portion is shortened and a short code is added instead, so it can never happen again — your original file name and the 3D format tag at the end (like "_LR") are never touched, only the settings tags in the middle.

## Update — September 22, 2026

**Faster: the main conversion screen's "Convert HDR to SDR" option (Video Filter tab) now uses your graphics card too.** This is the older, original version of the same feature the newer HDR-to-SDR improvements were built for — it had fallen behind: it was still entirely CPU-only for both reading and writing the video, while the newer versions of this same feature already used the graphics card. It now uses the graphics card for both when available, the same as the other two, with the same automatic, safe fallback to the old CPU method if anything about your specific video doesn't cooperate.

**Clarified: "SBS to 3D Blu-ray MVC" now tells you plainly which of its steps use your graphics card and which don't.** The actual 3D disc-encoding step ("Encoding 3D") has always run on the CPU only — the free program this tool relies on for that specific step doesn't have a working graphics-card mode on current hardware, and there's no other free option. That's always been true and isn't something this update changes, but now that the Fix Frame Rate and Convert HDR to SDR steps in the same tool *do* use your graphics card, it's easy to wonder why this one doesn't. The live progress now says "Encoding 3D (CPU/software)" right on screen during that step, and the Run button's tooltip explains why.

**Faster: converting HDR to SDR (in "SBS to 3D Blu-ray MVC" and the standalone "Convert HDR/DV to SDR" tool) now uses your graphics card to read the video too, not just to write it.** Found live while a user watched their own real 4K movie converting: the step already used the GPU to write the finished video, but was still using only the CPU to read the original — visible as unexpectedly high CPU usage during that step. It now uses the GPU for both when available, which should noticeably speed this step up and free your CPU for other things. If anything about your specific video makes that not work, it automatically and silently falls back to the old, always-reliable method — this can only make things faster, never break a conversion that used to work.

**Fixed: a real crash ("AttributeError: 'NoneType' object has no attribute 'name'") partway through conversion, on some video files.** A deep, low-level step that reads a video's technical details assumed one particular piece of information would always be available immediately — for most videos it is, but a third party hit a real file where it wasn't, and conversion crashed outright with a raw Python error, no explanation, while looking for scene cuts. It now recovers that information a different way when the first way isn't available, and refuses cleanly with a plain message in the rare case neither works, instead of crashing.

**New: "SBS to 3D Blu-ray MVC" can now convert HDR/Dolby Vision video to SDR for you, and there's a separate standalone "Convert HDR/DV to SDR" tool too.** 3D Blu-ray genuinely cannot carry HDR or Dolby Vision at all — there's no combination of the classic 3D Blu-ray format with HDR10/HDR10+, and Dolby Vision's own newer 3D-capable format is a completely different, modern one that today only the Apple Vision Pro headset can play — no 3D Blu-ray player, PowerDVD, or TV supports it. A new "Convert HDR to SDR automatically" checkbox (off by default) tone-maps your video down to standard range for you instead of just refusing, using the same technique this project's main pipeline already uses. Since this is a real, one-way change to the picture (you lose the HDR grade), it's off unless you turn it on. There's also a brand new standalone "Convert HDR/DV to SDR" tool (Standalone Tools tab) for converting any HDR video any time, not just for 3D Blu-ray — it offers a 10-bit output choice (keeps more of the original range), since that tool isn't limited by the 3D Blu-ray format the way the automatic option above is.

**Fixed: a real risk of visible color banding when converting HDR video to SDR.** Found and fixed the same day the HDR-to-SDR conversion above was built: the step that reduces the picture's color precision down to a normal range wasn't smoothing that transition, which can show up as visible "steps" instead of a smooth gradient in skies, dark scenes, and subtle lighting. Fixed in both the new HDR-to-SDR conversion and the main conversion pipeline's own existing "Convert HDR to SDR" option, which had the same gap.

**Fixed: "SBS to 3D Blu-ray MVC" could say "see the log box for the exact reason" with nothing actually in the log box.** If one of the programs this tool relies on (ffmpeg, FRIM, or tsMuxeR) crashed badly enough, nothing ever made it into the log, so that message just pointed at an empty box. It now recognizes when that's happened and tells you plainly that one of those programs crashed (naming the specific kind of crash when it's a common one), instead of a dead end.

**Fixed: opening any of the collapsible sections in the app (Standalone Tools especially) could permanently stop you from making the window narrower again.** A real user hit this right after trying the new Fix Frame Rate checkbox: expanding just one section (like SBS to 3D Blu-ray MVC's own settings) was enough to lock the window's smallest allowed size at whatever that section's full height needed, even after collapsing it again. This is the same class of bug already fixed once for switching between tabs — that fix just never got applied to expanding a section within a tab. Now fixed everywhere it could happen (Stereo Generation, Dual-Pass Depth Blend, Video Filter, and every Standalone Tools section).

**Improved: "Fix frame rate automatically" (SBS to 3D Blu-ray MVC) now shows real progress and runs faster.** The same user reported it sitting on one unchanging status for 20+ minutes with no indication of whether it was still working. It now shows a real percentage, elapsed time, processing speed, and estimated time left while it re-times your movie, the same as every other step in this tool. It also now uses your graphics card to do this step when available (instead of only the CPU), which should noticeably cut down that wait on most systems.

**New: the "SBS to 3D Blu-ray MVC" tool can now fix an incompatible frame rate for you.** 3D Blu-ray only allows 23.976 or 24 frames per second, so a video at any other rate (25fps and 30fps are common) used to just get refused. There's now a "Fix frame rate automatically" checkbox (off by default) that genuinely re-times the whole movie — picture, sound (pitch kept correct, not sped-up-chipmunk voices) and subtitles together — to whichever of 23.976/24 is closer, the same trick used for classic PAL/NTSC conversions. It's off by default and stays that way unless you turn it on, since it is a real, if usually small, change to your movie's speed and length (about 4% for a 25fps source) — this tool still never changes your movie's speed without you asking first.

**Fixed: updating could break 3DECKER on older graphics cards (GTX 900/700-series, GTX 10-series) with "CUDA error: no kernel image is available for execution on the device."** A recent update added support for the newest RTX 50-series cards, but the update process itself didn't know to keep using the older, compatible AI engine build for everyone else — so a working install on an older card could break the next time it updated. Updating now automatically detects your specific graphics card and picks the right build for it, the same way a brand-new install already did. If this already happened to you, just update again — it'll fix itself.

**Fixed: a real "OSError [Errno 129]" crash at AutoCrop Analysis, Quick Preview, AutoCrop Test, or Compare Presets — reliable, not occasional.** A background setup step was running in the wrong order relative to another one, which could leave the graphics card connection unable to do hardware-accelerated video decoding right after clicking Start (or those other three buttons) — every single time, on some setups. Unlike an earlier, related fix, this one had nothing to do with Software Fallback or the Compile setting — both were ruled out directly before the real cause was found. Confirmed fixed against a real conversion that had been crashing 100% of the time.

**New: "Pop Feather %" softens Foreground/Midground/Background Pop's edge.** These three settings (in the Depth Pop section) each push a chosen slice of the picture -- nearest bit, farthest bit, or everything in between -- and leave the rest completely alone. Right at the edge of that slice, a real user found a visible line: the push reaches its full amount, and the very next bit of picture just outside gets none at all. Pop Feather % (0 = off, the old behavior, unchanged) softens that edge into a gradual blend instead of a hard cutoff, the same idea already used to soften Protect Faces' own detection boxes. One setting covers all three Pop tools at once. Try 10 if you spot a line at one of their edges.

**New: a "Show Advanced Settings" checkbox on Stereo Generation, off by default.** That tab used to show 14+ settings at once with no grouping, mixing everyday controls (Depth Model, 3D Strength, Convergence Plane, Method) in with fine-tuning most conversions never touch (Auto 3D Strength, Resolution Preset, Convergence Smoothing, Pop-Out Boost's Max Negative Parallax, Protect Faces, IPD Offset, Synthetic View, Splat Blend Temperature). Now, by default, you see just the everyday controls; tick "Show Advanced Settings" at the top to bring back everything else. Nothing is lost when a setting is hidden — any value you already set for it keeps working exactly the same when you click Start, and ticking the box back on shows it again unchanged.

**Improved: Depth Model and Depth Resolution moved to the top of Stereo Generation, always visible.** They used to live inside the collapsed "Inpainting & Depth Source" section, even though Depth Model -- which AI reads your picture's depth -- matters for every conversion, not just the inpainting methods that section's other settings are actually about. They're now the first thing you see, and that section is renamed "Inpainting Settings" now that it only holds what's genuinely inpainting-specific (plus Stereo Processing Width, used by a couple of other methods). Pop-Out Limit / Boost's tooltip also now says plainly how it differs from the Foreground/Background/Midground Pop sliders further down, since they can sound like the same thing.

**New: Protect Faces.** A new "Protect Faces" setting, right under Pop-Out Limit / Boost, reduces the facial warping (the nose looking pulled toward the audience, the eyes distorted) that a strong 3D Strength or Pop-Out Boost can cause on a close-up face. A face's own real depth relief -- nose tip to eye socket -- is only a few centimetres, but once the face fills the frame that tiny relief gets stretched by whatever the rest of the picture is stretched by, and reads as exaggerated the same way everything else does. This detects faces (the same detector the Convergence Plane "face_detect" mode already uses) and gently flattens each detected face's own depth toward the middle of its own range before Pop-Out Boost sees it. Off by default (0.0); try 0.3-0.5 first. Only the detected face is touched -- everything else in the frame is untouched -- and a face the detector misses (in profile, partly hidden, poorly lit) is simply left as it was.

**New: Auto 3D Strength.** A new control right under 3D Strength picks the 3D Strength per scene from how close the shot looks, instead of one fixed value for the whole movie -- wide shots and landscapes get less, close-ups get more, the way a real stereo camera behaves. It uses an AI model (CLIP) to judge the shot, since iw3's own depth can't reliably tell a landscape from a face filling the frame. Pick a Mode (hybrid, cuts or smooth), an Auto Range (min/max), and how settled it should be (Auto Stability); 3D Strength becomes what an ordinary shot gets. Off by default. A debug option burns the strength used into the corner of the picture for testing. Built by Rowan (iw3-auto3d, MIT licence); its own automatic window-injection didn't fit 3DECKER's layout, so the controls here are 3DECKER's own, built to match.

**New: upscaling a Dolby Vision or HDR video now keeps it Dolby Vision / HDR.** Before, the waifu2x upscale wrote an ordinary 8-bit picture, which threw away the Dolby Vision data and turned HDR colours washed-out. Now an HDR or Dolby Vision video is upscaled as 10-bit HEVC with the right HDR colour tags, and the original Dolby Vision data is put back afterwards (for both the standalone Upscale tool and the after-conversion option, in every mode). A Dolby Vision file must be saved as .mkv.

**New: Full SBS 4K and Full Top-Bottom 4K for the stereo-aware upscale.** Pick "Stereo-aware Full SBS 4K" to make every eye a real 3840-wide picture (3840x2160 for a normal movie) packed side by side (7680x2160), or "Full Top-Bottom 4K" for 3840x4320. It works from any Half or Full SBS / TB file, so a 1080p Half SBS movie becomes a true Full 4K one. (The old "4K" choice only makes the whole frame 3840 wide, so a file that is already 3840 wide does not get any bigger.) The same two choices are in the after-conversion "Target" box.

**Fixed: the stereo-aware upscale gave the wrong playback speed for any movie that is not exactly 24 fps.** The smoothing step wrote its result without a frame rate, so everything came out at 24 fps: a 47.95 fps (RIFE) movie played at half speed and a 23.976 fps one slightly fast. It now keeps the movie's own frame rate.

**Fixed: Dolby Vision could not be put back on an upscaled file whose name contains "_rife".** A safety check meant for RIFE output refused it, although an upscale keeps the same frames. That name check is now skipped for the upscale (the exact frame-count check still runs).

**Fixed: in the Upscale tool, the Flicker Smoothing box (and 3D Layout) could stay greyed out after choosing a stereo-aware mode.** The boxes were only refreshed while the Mode list was still changing, which on Windows can still see the old choice, so they kept the previous mode's state. They now refresh again once the list closes. (The job itself always used the value shown in the box.)

**Much faster: the flicker-smoothing step of the stereo-aware upscale.** After each eye is enlarged, a smoothing pass calms flicker between frames. It analysed motion on the full enlarged frame on one CPU core, about 2 seconds per frame, so on a movie it took hours per eye while the graphics card sat idle. It now shrinks the frame to its final size first, uses lighter motion settings, analyses the motion at half size, and works on both eyes at the same time: about 6 to 7 times faster in tests (0.5 to about 3 frames per second per eye, both eyes together). There is a new "Flicker Smoothing" setting in the Upscale tool (Fast / Accurate / Off): Off skips the smoothing completely and makes that step about 70 times faster (minutes instead of hours). The enlargement itself (the AI model) is unchanged and is still the slowest part.

**New: the after-conversion steps now chain into ONE file.** Before, ticking Upscale with waifu2x, RIFE and Restore Audio & Subtitles gave separate files, because each step started again from the plain converted movie. Now they run in order on each other's result: upscale first (it is the slowest step, and RIFE doubles the frame count), then RIFE, then Dolby Vision is put back, then all audio and subtitles are restored. The names stack, for example "..._w2x_rife_alldub.mkv", and that last file is the one to keep. A step that is off or fails is skipped and the chain carries on. This works in the normal conversion and in Dual-Pass Depth Blend. I also corrected the RIFE tooltip, which still said RIFE could not be used with Preserve Dolby Vision.

**Faster: the waifu2x upscale now uses the graphics card's video encoder instead of the CPU.** While waifu2x enlarged each frame, the CPU (about half of all cores) was busy compressing the result with software H.264 and the GPU had to wait for it. Every pass (split, each eye, smoothing, join, and the whole-frame mode) now encodes with the GPU's HEVC encoder when there is one, so the CPU stays free and the GPU keeps working. Files are now 8-bit HEVC instead of H.264 (H.264 on the GPU stops at 4096 pixels, and an upscaled frame is wider than that). If your computer has no NVIDIA video encoder it works as before.

**Fixed: the standalone Upscale tool now shows real progress in every mode.** The stereo-aware modes run four steps (split, upscale each eye, smooth, join) and the biggest one showed nothing. Every step now shows its frames done, speed (fps), time elapsed and time left, and says which step and which eye it is on. The after-conversion stereo upscale shows progress in the main bar too.

**Improved: the Pop-Out Boost now goes up to 3.0 (it stopped at 2.0).** Useful when you use a higher Convergence (which leaves less room in front of the screen) and want the same pop-out: for example Convergence 0.6 needs a boost of 2.25 to match Convergence 0.4 with 1.5. The dropdown now also offers 2.25, 2.5 and 3.0, and the slider covers the whole range. Very large boosts stretch the picture edges harder, so keep Edge Fix at 3 and 2 or higher and check for halos on close objects.

**Fixed: the 3D tag is now kept on the final file when you use RIFE or Restore Audio & Subtitles.** The file name said `_smtag` (3D tag on), but the tag was only set on the first file. RIFE, the Dolby Vision re-attach and the audio/subtitle restore each make a new file, so the final one was not marked as 3D and VLC or a TV could not switch to 3D by itself. It is now set again on every file those steps produce.

**Improved: your file name now always says which inpainting model was used.** With any inpainting method, the name now includes `_im` plus the model (for example `_imlight_inpaint_v1` or `_imRowan_High-Depth_Inpaint_e594-Medium`). Before, the default model was left out. The model is also stored inside the file's information (the `iw3_inpaint_model` note). The Pop-Out Boost / Limit is now named too: `_pob125` means a boost of 1.25, `_pol70` means a limit of 0.7 (nothing is added when it is off), and it is stored inside the file as `iw3_max_negative_parallax`. Names for methods that don't use inpainting are unchanged. Note: because the default now appears in the name, the resume feature will not recognise a half-finished file made under the old naming.

**Fixed: an update no longer fails because of one dropped internet connection.** Updates and first-time setup download a few helper packages from GitHub. If the connection was reset for a moment, the whole update used to stop with a long error. It now waits 10 seconds and tries again, up to 3 times, and says so on screen, before giving up.

**New: Rowan's High-Depth inpainting model, bundled.** A community-made inpainting model (by Rowan) built for
strong 3D. It fills the gaps that open up behind popped-out objects more cleanly, and it comes with three
helpers: better detection of the smeared band at depth edges, a mode that runs the model small but keeps your
full-resolution picture, and a screen-edge fix so "Preserve Screen Border" works with forward_inpaint. Pick
"Rowan_High-Depth_Inpaint_e594-Medium" in "Inpainting Model" (Method: forward_inpaint, Inpaint Max Width 1280 or
1920). Best at divergence 8 and up. It downloads by itself the first time you use it (about 83 MB). On a first short
test it was about as fast as the default and used a little less video memory; the picture differs mainly along
depth edges. Works from the command line too.

## Update — September 20, 2026

**Fixed: a confusing "HTTP Error 404" when an optional inpainting model can't be downloaded.**
The three optional "Aether" inpainting models are downloaded from the project's GitHub page the
first time you use one. If a model can't be downloaded, you now get a clear message that names the
model, says what went wrong and tells you what to do (pick "light_inpaint_v1", the recommended one,
or check your internet connection) instead of a raw error code.

**Improved: every step after the conversion now shows real progress in the main bar.** Before,
steps like "Restoring Audio & Subtitles", the Dolby Vision steps and the waifu2x upscale showed only
"running 01:05" with a full bar. Now each one fills the bar and shows the numbers that fit it:
frames done, speed (FPS) and time left where frames exist (RIFE, the upscaler, reading the movie for
Dolby Vision); GB done, MB/s and time left for file work (copying, pulling out the video and Dolby
Vision data, attaching it, packing the file); and percent plus time left for restoring audio and
subtitles. The same live numbers appear in the standalone RIFE tool's Dolby Vision step. Steps that
finish in a second still jump straight to done.

**Improved: the RIFE step of a normal conversion now shows real progress.** During "Interpolate
frames with RIFE after conversion" the bar used to show only how long the step had been running.
It now shows frames done, speed (FPS), elapsed time and the estimated time left, like the other
steps. Pressing Cancel during RIFE now also stops it and removes the unfinished file.

**Fixed: "SBS to 3D Blu-ray MVC" now includes text subtitles.** Most MKV files carry text
subtitles (SRT/ASS), which a Blu-ray can't hold directly, so they were silently left out and the
disc image played with audio but no subtitles. The tool now turns them into real Blu-ray subtitles
(with a suitable font for Chinese, Japanese, Korean, Thai, Hindi and Arabic), up to the disc's limit
of 32 tracks, and the log lists every track it converted or skipped. Subtitles on the disc sit at
screen depth (they don't float in 3D).

**New: make objects come out MORE toward the audience.** The old "Max Pop-Out Limit" could
only reduce how far things come out of the screen. It is now "Pop-Out Limit / Boost" and works in
both directions: below 1.0 it limits pop-out as before, 1.0 is off, and above 1.0 (1.25, 1.5, 2.0 or
anything up to 2.0) it makes things in front of the screen come out further (1.5 = 50% more). Things
behind the screen are not changed. Very strong values are tiring to watch and stretch the picture
edges harder, so try 1.25 first on a short clip. (If Convergence is 0, nothing is behind the screen,
so this then acts like raising 3D Strength.)

**Fixed: RIFE (smoother motion) no longer causes colour banding on HDR/10-bit movies.**
RIFE used to save its result in 8-bit colour even when your movie was 10-bit, which shows up
as visible stripes in skies, dark scenes and fades. It now keeps 10-bit when the movie is 10-bit
and the output is H.265 (the normal choice for HDR). H.264 output stays 8-bit on purpose for
player compatibility. Files smoothed before this update still have the banding and need to be
made again.

**Fixed: "Restore Audio & Subtitles" together with RIFE.** The restored-tracks file used to be built
from the un-smoothed video, so you got one file with smooth motion but no extra tracks and another
with all the tracks but no smoothing. It now adds the tracks to the smoothed file
(`..._rife_alldub.mkv`). The Dual-Pass Depth Blend mode also used to ignore "Restore Audio &
Subtitles" completely; it now honours it too.

## Update — September 19, 2026

**Fixed: RIFE (smoother motion) and Preserve Dolby Vision now work together.** Before,
the two options refused to run in one job because RIFE creates new in-between frames that
have no Dolby Vision data, so a smoothed file always lost its Dolby Vision. Now you can tick
both: the app converts, smooths with RIFE (forced to H.265, which Dolby Vision needs), and then
automatically puts the original Dolby Vision data back, giving each new in-between frame a copy
of its nearest real frame's data. Checked on a real 4K Dolby Vision movie. If putting it back
ever fails, you still get the smoothed video (just without Dolby Vision) and the log says why.
Only Dolby Vision is carried over this way, not HDR10+. This also works when the Dual-Pass
Depth Blend option is on.

**New: Dolby Vision + Cancel in the standalone RIFE tool (Tools tab).** Under "Original DV
Source" you can pick your original Dolby Vision movie; after smoothing, the tool
automatically puts the Dolby Vision back (it switches the output to H.265 for you). Leave it
empty for the old behaviour. If your 3D video already has Dolby Vision (you converted with
"Preserve Dolby Vision"), you don't need the original movie at all: pick the 3D video itself
there, or leave it empty and answer Yes when the tool asks whether to keep it. There is also a new Cancel button that stops the job; if you cancel
during smoothing, the unfinished file is deleted.

**Fixed: Live 3D no longer breaks when you resize the captured window.** Resizing the window
you're streaming (or changing screen resolution) used to crash the stream, cut off the picture,
or stretch it. The stream now keeps its size, fits the new picture inside it with black bars
instead of distorting it, and resets its depth smoothing so the 3D effect doesn't wobble.

**New: 3D Blu-ray Import (Tools tab).** Got a real 3D Blu-ray disc (a disc image
or a ripped disc folder)? Pick it, pick where to save, and 3DECKER turns it into a
normal 3D video file you can play in VLC, MPC-HC or on a 3D TV. It finds the main
movie by itself, reads both eyes' pictures from the disc, and keeps the disc's
audio tracks and subtitles. You choose the 3D arrangement — Full or Half
Side-by-Side, Full or Half Top-Bottom, or Frame Packed (which many TVs detect
automatically) — and the video format (GPU-accelerated H.265 by default, or
CPU H.265 / H.264). A progress bar shows how far along it is and a Cancel button
stops it cleanly. Needs about 25 GB of free space for temporary files while it
works (deleted afterward). It cannot open copy-protected discs; rip those to an
ISO or folder first with a separate tool. New installs and updates fetch the two
small helper programs it needs automatically.

**Also new: a "Lossless 3D Blu-ray ISO" choice in that same tool.** Instead of making
a video file, it copies the disc's own 3D video into a new 3D Blu-ray ISO with no
re-encoding — zero quality loss, all audio and subtitle tracks included. Play it
on a 3D Blu-ray player or in PowerDVD, or keep it as a perfect backup. (VLC and
MPC-HC can't play this kind, so use the other layouts for those.)

**New: "SBS to 3D Blu-ray MVC" (Tools tab).** Turns one of your own 3D videos
(side-by-side or top-bottom, full or half) into a real 3D Blu-ray disc image
you can play in true full-resolution 3D on a 3D Blu-ray player or PowerDVD, or
burn to a BD-R. It splits the two eyes, encodes them as a proper 3D Blu-ray
pair, and keeps your audio and picture subtitles. 3D Blu-ray only allows
1920x1080 at 23.976 or 24 frames per second, so other frame rates are refused
instead of quietly changing your movie's speed. The encoding runs on the CPU
(no GPU option exists for this format on current hardware) at roughly
real-time speed or faster.

**New: "Upscale with waifu2x" (Tools tab).** The upscaler that could only run
automatically after a conversion is now also a tool you can run on any video,
any time. Pick "Whole frame" for a normal enlargement, or "Stereo-aware 4K / 8K"
for side-by-side or top-bottom 3D videos — that one splits the two eyes,
upscales each separately (so the AI never blends the seam between them), smooths
flicker, and puts them back together at exactly 4K or 8K width. Includes a
progress bar and a Cancel button. Upscaling is slow — try a short clip first.

**Fixed: Scene Batch was quietly limiting the GPU video quality to about 18 Mbps.** Scene Batch's three GPU (hevc_nvenc) steps - the prepared master made from your source and the two steps that join the finished scenes - ignored their quality number below about 18, so on 4K movies the master and the joined result were held to roughly 18 Mbps no matter what. They now really use their quality settings (about 67 Mbps for the master and 51 Mbps for the joined video on a 4K test clip), so expect larger temporary files and better quality. The main conversion, RIFE, Sharpen and the waifu2x upscale were checked and were never affected.

**Fixed: in 3D Blu-ray Import, the Quality setting did nothing below 18 when using the GPU (hevc_nvenc) video format.** Quality 8, 14 and 18 all produced the same file, because the GPU encoder quietly limited itself to about 19 Mbps. Now the Quality number really controls the file size and picture quality (for example 14 gives roughly 65% more data than 18 on the test disc). The default of 18 now uses somewhat more data than before on demanding scenes.

**Fixed: on a first launch, the bottom row of the window (progress bar and Start button) could sit below the bottom of the screen.** On a fresh install the window opens a little way down from the top of the screen. If the screen was shorter than the window (a common 1080p monitor, a high Zoom level, or Single Page layout), the app shrank the window but forgot to move it up, so the Start row hung off the bottom edge. The window now moves up so everything stays visible. Existing installs with a saved window position didn't see this.

**Auto-crop for 3D Blu-ray Import and SBS to 3D Blu-ray MVC.** Both tools have a new Auto-crop choice (off by default) that finds black bars around the picture and removes them from both eyes by the same amount, using the same detector as the main conversion. In 3D Blu-ray Import it makes a widescreen film's video contain only the picture (for example Full Side-by-Side becomes 3840x804 instead of 3840x1080), and the 4K layouts keep the picture's true shape. A 3D Blu-ray frame is always 1920x1080, so in SBS to 3D Blu-ray MVC it can't make the frame smaller - it only tidies uneven edges and off-centre pictures. It isn't used for the Lossless 3D Blu-ray ISO, which copies the disc untouched.

**4K layouts in 3D Blu-ray Import and SBS to 3D Blu-ray MVC.** The 3D Layout list in 3D Blu-ray Import now also offers Full Side-by-Side 4K, Half Side-by-Side 4K, Full Top-Bottom 4K and Half Top-Bottom 4K (each eye enlarged to 4K - a plain enlargement, so for real AI upscaling run the result through the Upscale tool afterward). SBS to 3D Blu-ray MVC has the matching 4K choices in its Input Layout list, picked automatically from your video's size; a 3D Blu-ray itself still holds 1080p per eye. Full Side-by-Side 4K is 7680x2160, which many players can't handle.

**Tool titles on the Standalone Tools tab are now all blue.** Some (Add Audio Track, Restore All Audio Tracks, Sharpen, RIFE and the newest tools) were still black, which was hard to read on the dark theme.

**Safety pop-ups on the buttons that are easy to hit by mistake.** Cancel,
Suspend, Quick Preview and 3DECKER Preferred now ask "are you sure?" first (and
Clear All already did). "No" is the pre-selected answer, so an accidental Enter
key does nothing. Resume (un-pausing) doesn't ask.

**Fixed: 3D Blu-ray Import changed the colors slightly.** The video's color
label was being applied in a way that also shifted the colors a little. Now
it only labels them — the picture is a bit-for-bit match with the disc.

---

## Update — September 18, 2026

**Dark mode is now a real, working option — a new "Theme" dropdown next to
Layout in the toolbar (System / Light / Dark).** This app already had the
code to follow Windows' own Light/Dark setting, but a later visual pass
always forced its own light color scheme on top, regardless of what Windows
was set to — so Windows' dark mode setting was silently having zero effect
on this app for a while. Now you can explicitly force Light or Dark
regardless of Windows, or leave it on System to follow Windows like before.
Switches instantly, no restart needed.

**Fixed: switching to a tab with fewer settings (like Video Encoding) left
the window way oversized, wasting a lot of empty space.** Real feedback from
someone trying this app out: "other pages are extremely empty with only 1/3
of screen space being used." The window now resizes itself to fit whichever
tab you're actually looking at, instead of staying sized for the busiest tab
(Stereo Generation) no matter which one is open. Note this means the window
will now visibly grow/shrink as you click between tabs — that's the point,
not a bug, but it is a real behavior change from before. (A first version of
this accidentally stopped you from manually shrinking the window past a
certain point afterward — caught and fixed the same day; you should be able
to drag it as small as before again, regardless of which tab is open.)

**New setting: "Max Pop-Out Limit," a safety cap on how far anything can pop
out toward you.** This is different from Convergence Plane — Convergence
only sets *where* the screen depth sits, it doesn't limit how far a close
object can end up popping out past it. Max Pop-Out Limit is a hard ceiling on
the actual pop-out amount, independent of Convergence and 3D Strength, in the
Stereo Generation tab right below Convergence Smoothing. Defaults to 1.0
(off — nothing changes unless you lower it). If a specific shot's close-up
pop-out feels uncomfortable, try 0.7 or 0.4 before going all the way to 0.0
(which removes all pop-out).

**Fixed: Auto Resume caused audio to drift further out of sync with the video
every time a job was stopped and resumed.** Real user report — noticed the
delay growing worse each time a conversion was paused/resumed. Two separate
bugs were causing this, both now fixed:
1. Progress was tracked using small time measurements that each carried a
   tiny rounding error, which added up across every resume. Now tracked by
   exact frame count instead, so nothing can drift.
2. The step that stitches your resumed segments back into one file was
   silently failing in some cases (specifically, when a job was resumed from
   a segment recovered after a crash or force-stop) and falling back to a
   less reliable method that could drop frames. Fixed directly.
Verified on a real test clip across 3 stop/resume cycles: the final video's
frame count now matches exactly what was recorded during conversion, with
audio and video staying within milliseconds of each other throughout.

**Half SBS and Half TB videos now signal "this is 3D" directly to real 3D
TVs and players**, when using the H.264 video codec option. Real 3D
Blu-rays and TVs look for a specific marker in the file to automatically
switch into 3D display mode — previously this app only added a marker
software players could read (the file still played fine everywhere, it
just meant some TVs needed you to manually select the 3D mode yourself).
Half SBS already had the real marker; Half TB is now fixed to match. Only
works with the H.264 codec option — HEVC and NVENC don't support this
marker at all, so this doesn't apply if you're using those.

## Update — September 17, 2026

**New checkbox: "Restore Audio & Subtitles from Source after conversion,"
right on the main conversion screen.** The main conversion has always kept
only the FIRST audio track from your source (silently dropping other
languages) and every subtitle track (dropped entirely, not just extras). Turn
this checkbox on and it fixes both automatically once your conversion
finishes — no separate tool, no re-picking files, no re-typing your Start/End
Time trim range. It already knows your source and your finished output, since
it's the same job. Saved as a new `_alldub` file next to your converted
video — the original conversion output is never touched, even if this step
runs into trouble. A source with audio but no subtitles (or vice versa) isn't
treated as an error — whatever it has gets restored. The standalone "Restore
All Audio Tracks" tool (Tools tab) is still there too, for audio-only
restoration on a file you've already converted separately.

**Fixed: Restore Audio & Subtitles (and RIFE Frame Interpolation, and the
waifu2x upscale step) could silently do nothing when your Output was set to
a folder instead of an exact filename** — the normal way most people use
this app. All three of those post-conversion steps were looking at the
wrong file path in that case, so they'd quietly fail instead of running.
Fixed for all three. If you turned on "Restore Audio & Subtitles" and didn't
get the extra tracks you expected, this was why — it should now work
correctly.

**Fixed a real depth-mapping bug in "Any_V3_Metric_Large_Native"** (the new
depth model added earlier this update): the sky was being treated as the
*closest* thing in the picture instead of the farthest, which could make
distant background elements pop toward the viewer and overlap strangely with
closer objects — especially noticeable on sky-heavy or space-themed footage.
Confirmed and fixed by directly comparing a real frame's depth map before and
after. `Any_V3_Metric_Large` (the original, non-"Native" option) was never
affected by this.

**New depth model option: "Any_V3_Metric_Large_Native."** A real gap was found in
how the existing `Any_V3_Metric_Large` model works: it's genuinely a "metric"
depth model (predicts real-world distances), but internally it was being
processed the same way as every non-metric model — never specially handling its
absolute-scale output. This new option is a duplicate that fixes that specifically
— same underlying model/download, but with its real distance values handled
correctly instead of run through a transform meant for a different kind of
model. **Your existing `Any_V3_Metric_Large` option is completely untouched** —
same behavior as always, nothing changes for it. This is purely a new, additional
choice in the Depth Model dropdown for anyone who wants to try the
properly-corrected version alongside the original.

**New standalone tool: "Restore All Audio Tracks."** iw3's own conversion has
always kept only the FIRST audio track from your source movie — if your source
has multiple languages, the rest silently didn't make it into the converted file.
That's not something the main conversion changes (it's just not its job), but you
can now fix it afterward: point this new tool at your converted 3D video and your
original source movie, and it replaces the converted file's one audio track with
every track from the source, each keeping its own language and name automatically
— no need to pick languages or re-type track names by hand. If your converted
video is only a short clip of a longer source movie, optional Source Start/End
Time fields trim the source's audio to match, the same way Add Audio Track's own
trimming already works. Find it on the Tools tab, right below Add Audio Track.

**RIFE Frame Interpolation (Standalone Tool) now shows real progress too — frames,
percentage, FPS, elapsed time, and ETA — instead of a frozen "Running..." message
for however long the interpolation takes.** Same fix Sharpen and Retroactive
HDR/DV Reinjection already got, now extended to RIFE. Nothing else about how RIFE
works changed — this is purely visibility into a job that was already running,
now with a live bar and live numbers instead of silence.

## Update — September 16, 2026

**The Retroactive HDR/DV Reinjection tool now handles a real, tricky case: your
Dolby Vision source and the file you actually converted are different releases
of the same movie.** A UHD Dolby Vision disc and, say, a 1080p REMUX of the
same film often don't start (or end) at exactly the same point — different
leader/logo lengths, different end-credit lengths. A new checkbox, "Allow
Converted To Run Longer (different release)," lets the tool accept a converted
file that runs a bit longer than the source once trimmed, instead of refusing
outright. It relies on dovi_tool's own real, tested behavior for the gap: the
last few seconds just repeat the closest real Dolby Vision metadata instead of
being left ungraded. Only allows the converted file to run longer, never the
reverse — if your source has extra content that never made it into the
converted file, that's still treated as a likely wrong Start/End Time and
refused, same as before.

**That same tool's pre-flight check is also a lot faster now.** It compares
your source and converted files frame-by-frame before doing anything, which
means fully decoding both — that step was using a slower method than it
needed to. Switched to a faster one (same exact frame-count check, just
quicker to run) — confirmed roughly 6.5x faster in real testing. GPU
decoding was tested too but deliberately NOT made the default: real timing
showed it wasn't reliably faster, and was actually slower whenever your GPU
was already busy with another job.

**And a real safety fix for that same tool, found the same day: it will now refuse
if your source and converted files don't actually match in dynamic range (one is
HDR, the other isn't).** A real Dolby Vision RPU only makes sense grafted onto the
exact picture it was created for — if your converted file was made from a plain
SDR release while your source is a genuinely HDR-graded disc, injecting the HDR
disc's Dolby Vision metadata onto it doesn't just risk a small quality hit, it
produces a badly overbright, wrong-looking result on any Dolby Vision-aware
screen. The tool now checks this up front (in seconds, no waiting) and refuses
with a clear explanation instead of quietly producing a broken file. If you hit
this, the correct fix is converting the movie 3D directly from the real HDR
source with "Preserve Dolby Vision" turned on, not grafting metadata after the
fact.

**The standalone Sharpen tool now shows real progress — a bar, a frame count, and
a live percentage — instead of just a frozen "Applying Sharpen..." message.**
Previously there was no way to tell how far along a Sharpen job was or how much
longer it would take; now it updates live as the job runs, and settles cleanly
at 100% when it finishes.

**And a real bug found while building that: Sharpen always produced an H.264
video, with no way to change that — which silently broke Dolby Vision/HDR10+
reinjection afterward, no matter what order you ran the two tools in.** A new
"Output Codec" option (same choices as the RIFE Frame Interpolation tool
already offers: H.264 default, or H.265/HEVC via CPU or GPU) lets you pick
HEVC output when you plan to reinject DV/HDR metadata into a sharpened file
afterward. Leave it on the default if you don't need that — nothing changes
for anyone who doesn't touch this new control.

**The Retroactive HDR/DV Reinjection tool now shows real progress too, the same
day it was asked about.** Its pre-flight check decodes your full source and
converted files before doing anything (to verify they actually match) — that
step now shows a live bar, elapsed/total time, and percentage for each file
being checked, instead of a frozen "Running..." message for however many
minutes that takes on a long movie.

**And a new "Frame Count Tolerance" field on that same tool.** Your Start/End
Time can be exactly right and the tool can still see a source/converted frame
count off by a couple of frames — that's just ffmpeg's trim seeking being
timestamp-approximate, not a real problem, but until now it required manually
running a command-line flag to get past it. This new field (defaults to 5)
lets small, routine gaps like that through automatically. It's not a fix for
an actually wrong time range or an incomplete conversion — those still refuse
as before, exactly as they should.

**And the Start/End Time fields on that same tool now accept fractional
seconds (e.g. 00:03:13.73), not just whole seconds.** Real clip durations are
almost never an exact whole number of seconds — previously you had to round,
which could itself cause a small, entirely avoidable frame-count mismatch.
Typing the exact value now avoids that altogether.

## Update — September 15, 2026

**A new depth model family: Metric3D v2.** Five new choices in the Depth Model
dropdown (Metric3D ConvNeXt Tiny/Large and Metric3D ViT Small/Large/Giant2), a
model VisionDepth3D also offers that iw3 didn't have before. Downloads itself
automatically the first time you pick it, same as the other newer models. Its
working resolution is fixed by the model itself, so the Depth Resolution field
greys out when one of these is selected — that's expected, not a bug.

**And an even bigger one: MoGe-3, Microsoft's newest depth model (2 new choices:
MoGe3 ViT-L and ViT-G).** In real side-by-side testing on your own footage, this
one captured noticeably finer detail than anything else in the app — individual
fingers, thin wire/branch structures that other models blur together. It's a bit
heavier (more GPU memory, slightly slower) than most other options, so it's
offered as a choice, not a replacement for the defaults.

Two other candidates (LBM Depth and FlashDepth) were investigated and NOT added:
LBM Depth's output came out flat/low-detail in real testing, and FlashDepth has a
hard technical blocker (it needs an older, incompatible version of a core library
this app can't safely install) — so neither was worth shipping.

**A new "Clear All" button** sits next to Load/Save/Delete in the toolbar. It resets
every setting back to the app's own defaults and empties the Input/Output boxes,
after asking you to confirm — handy before taking a screenshot to share, or just to
start fresh without closing the app.

**A new experimental Method option: `mlbw_l2_cycle`.** Found by auditing the
project's own official model host for anything real and unused — turned out to be
an alternate-trained version of the existing mlbw_l2 warp method that was never
exposed anywhere. Real side-by-side testing on real footage found it genuinely
produces different results, but no consistent "better" either way — so it's offered
as a choice to try for yourself, not a new recommended default. Only works at 3D
Strength 4 or below (it'll tell you clearly if you go higher).

**Two more Depth-Anything-3 sizes: Giant and Nested-Giant-Large** — bigger than
anything else in the Any_V3 family (1.15B/1.40B parameters). These stay hidden in
the dropdown unless you've already downloaded the checkpoint yourself, because
(unlike every other model here) they're licensed for personal/non-commercial use
only, not for a shared distribution. Loading one for the first time needs one
extra manual step (`pip install evo`) — the app will still auto-download the
checkpoint itself once that's in place.

**Fixed a real bug: large washed-out/striped patches when using the MoGe3 depth
models with the `mlbw_l2_inpaint` Method.** Tracked down to a real quirk in the
small helper network that method uses to predict where to fill in gaps — it could
get confused by unusually smooth/flat areas of depth (which MoGe3's cleaner depth
maps produce a lot more of than other models) and paint a wide banded patch
instead of a real gap. Reproduced the bug on a real scene from actual footage,
confirmed the exact mechanism, and shipped a fix that cut the affected area
roughly in half and eliminated the worst, whole-background version of it in
testing. It's a big improvement, not a full guarantee yet — if you still see any
banding with this combination, switching either the depth model or the Method
remains a reliable workaround.

**Fixed a real bug: the Metric3D depth models could go nearly blank on movies with
black letterbox bars.** A single thin strip of pure-black bar was enough to
confuse the model into predicting one wild "impossible distance" value there —
and because the app always stretches its depth display across the true lowest
and highest values in the frame, that one tiny sliver alone could crush 99%+ of
the real depth detail for the whole frame into a washed-out result. Since most
real movies have those bars, this could have been quietly hurting conversions
with any Metric3D model. Found and fixed the same day it was noticed, confirmed
on real footage: the affected frame went from nearly blank back to full, sharp
depth detail, with no change to normal (non-letterboxed) frames.

---

## Update — September 14, 2026

**4 new Depth-Anything-3 depth models** (Small, Base, Large-1.1, and Metric-Large)
join the depth model list, matching what VisionDepth3D already offered — plus 8
more existing depth models (Video Depth Anything Base/Large, its Streaming
counterparts, and Distill Any Depth Base/Large) that now download themselves
automatically the first time you pick them. Previously several of these couldn't
even be selected on a fresh install because there was no way for them to download
in the first place.

**A real GPU memory problem was tracked down and fixed.** If you used Flicker
Reduction with a high Buffer setting, a large pool of GPU memory could build up
during a conversion and never come back down afterward — only closing the whole
app released it. This is now fixed and releases itself automatically the moment
a job finishes, confirmed on a real clip: usage went from over 20GB stuck-forever
down to under 100MB right after the fix.

**Every setting's title now shows a tooltip on hover, not just its input box.**
100% of this project's settings are documented now, both label and control.

**Several confusing messages were fixed**, including updates that reported a
false "Error" even after actually succeeding, and a leftover "Press any key to
continue" message after updates that did nothing no matter what you pressed.
torch.compile also now explains itself instead of silently refusing to turn on
when your Device dropdown is set to "All CUDA Device."

**A new "What's New" button shows this changelog right inside the app**, next
to the update-check buttons — no more needing to leave the app or hunt for
this file on disk to see what's changed.

**Object Stability got a new "Speed" option**, and the window can now be
resized much smaller. Object Stability's motion tracking runs on your CPU
and can noticeably slow a conversion down — a new Accurate/Fast choice lets
you trade a little motion-tracking precision for real speed. Separately, the
toolbar and the Start/Suspend/Cancel row now wrap onto extra rows instead of
getting cut off, so the window can be dragged down to about 300px wide
instead of stopping at over 640px.

---

## Update — September 10, 2026

**A friendlier main screen.** The Stereo Generation tab (the one you use on every
conversion) now has real sliders you can drag for the settings you adjust most — 3D
Strength, Convergence, Edge Suppression, and more — instead of only typing numbers into
a box. The long lists of less-common settings are now tucked behind small, clickable,
color-coded sections (like "Pop & Divergence" or "Stability & Flicker") that stay
collapsed until you actually need them, so the tab isn't a wall of controls anymore.
Dual-Pass Depth Blend, Video Filter's batch-processing options, and every Standalone
Tool got the same treatment — each one is now a compact card you expand only when
you're using it.

**Updating the app is clearer now.** There used to be one "Check for Updates" button
that was ambiguous about which project's updates it was actually looking at. That's
been split into two genuinely separate, unmistakable buttons: **"Check for 3DECKER
Updates"** (this project's own new features, UI changes, and fixes) and **"Check for
Nagadomi Updates"** (the original open-source nunif project this tool is built on).
Each one shows you exactly what's new before anything installs, with its own
**"Install Update Now"** button right on that same screen — no more guessing which
button does what, and no separate step needed to actually apply what you just saw.

**The app also quietly lets you know when an update is available**, right when you
open it — no popup at all if you're already current, so this never gets in your way.

**Naming and branding cleanup.** The window title now simply reads "3DECKER" instead
of a long technical string. The app launcher was renamed from `iw3-gui.bat` to the
correct `3decker-gui.bat`, and the app now has its own dedicated icon.

---

## 3D Conversion Quality

**Dual-Pass Depth Blend — combining two AI "depth" models into one better result.**
A single AI depth model is fast, but it can miss fine detail like hair or foliage,
or simply have its own particular weaknesses. Dual-Pass Depth Blend runs *two*
different depth models on your video and blends their results together frame by
frame, leaning on the second model specifically where it helps most (like sharp
edges) without letting it override the first model everywhere. The two models are
always loaded one at a time, never both at once, so this doesn't require double the
graphics card memory. Every step of this process saves its own progress, so if it's
interrupted (a crash, a reboot, closing the app) it picks back up instead of
starting the whole thing over.

**Subpixel Z-Splat — smoother edges where objects overlap.** When the 3D
conversion shifts pixels sideways to create the 3D effect, two different source
pixels can occasionally land on the exact same spot. The old behavior picked one
winner and threw the other away, which could create a slightly hard, jagged edge.
This new option (available as a stereo rendering method) blends the two pixels
together based on which one is genuinely closer to the camera, producing a
softer, more natural edge instead of a hard cutoff.

**Depth Detail Refinement — cleaning up noisy depth without smearing it.** Depth
models sometimes produce small speckles of noise within a single frame. This
feature smooths that out using a technique (a "bilateral filter") that respects
real edges instead of blurring across them. We also tried adding a contrast-boosting
step (CLAHE) on top of this — real testing showed it actually made noise worse, not
better, so it was dropped entirely rather than shipped as a half-working option.

**Edge Suppression and Edge Repair — reducing double edges and fringing.** When
Dual-Pass Depth Blend combines two models, they sometimes disagree slightly on
exactly where an edge is, which can create a faint doubled or ghosted outline.
Edge Suppression turns down the second model's influence right at those edges so
they don't fight each other. Edge Repair is a separate, final cleanup pass that
works on *any* conversion method (not just Dual-Pass Blend) — it looks at the
finished 3D picture, finds real depth edges, and gently smooths a thin band around
them to reduce fringing. Both are adjustable, off by default until you turn them on.

**Depth Scale Alignment — making sure both models agree on "how far away."**
Different depth models don't always use numbers the same way — one model's "far"
might not line up with another's. This optional pre-blend step lines up the two
models' depth ranges so blending them doesn't create a visible seam.

**Object Stability — reducing depth "wobble" on individual objects.** Beyond the
overall smoothing described below, Object Stability tracks how objects actually
move (using real motion tracking on the picture, not the depth map) and carries
each object's own depth history along with it as it moves. This has extra dials —
a hard cap on how much depth can jump frame to frame, extra smoothing in flat
areas where flicker is most visible, and reduced smoothing right at real depth
edges so fast motion doesn't lag or smear. A new **Speed** option (Accurate/Fast)
lets you trade a bit of motion-tracking precision for real conversion speed —
this motion tracking runs on your CPU rather than the graphics card, so it can
meaningfully slow a conversion down; Fast eases that cost for anyone who wants
Object Stability without the full time penalty.

---

## Depth Models

**4 new Depth-Anything-3 options.** Small, Base, Large-1.1, and Metric-Large join
this project's existing depth model list, matching what VisionDepth3D already
offered. A crash that happened when picking Large-1.1 on a real conversion was
found and fixed shortly after adding it — it's now working correctly, alongside
the also-new Metric-Large.

**8 more depth models now download automatically when you pick them**, the same
way the Depth-Anything-3 models above already did — the Base and Large sizes of
Video Depth Anything (regular and Streaming), plus Distill Any Depth Base/Large.
Previously these couldn't even be selected on a fresh install, since the file
they needed had no way to download itself; now picking one just works, and the
file downloads the first time you use it. (Two similarly-named, larger models
stay manual-download-only, since their license specifically requires you to
download them yourself rather than this app doing it for you.)

**A new "Resolution Preset" quick-fill dropdown** sits next to Depth Resolution,
letting you pick from the same 21 resolution values VisionDepth3D offers instead
of needing to know the right number to type in yourself.

---

## Keeping the 3D Effect Steady (Flicker Reduction & Scene Awareness)

See the README for a plain-language introduction to this whole area. In short: 3D
depth can flicker or "breathe" from frame to frame, especially with faster, less
memory-aware depth models. This project added a full smoothing toolkit, tuned and
re-tuned many times based on real footage:

- **Flicker Reduction** with an adjustable Decay Rate and Buffer Size, plus a
  **Genre Preset** quick-fill (Fast Action / Medium-Magical / Drama-Slow-Paced) so
  you don't have to guess starting numbers.
- **Motion-Adaptive Smoothing**, which automatically eases up on smoothing during
  fast motion (never the reverse), so action scenes don't look laggy.
- **Scene Boundary Detection**, so smoothing resets cleanly at every real cut
  instead of blending two unrelated shots together.
- **Auto EMA by Scene Length** — instead of one fixed smoothing setting for an
  entire movie, this automatically picks a smoothing strength based on *each
  individual scene's own length*, using one of nine selectable built-in tables
  (including two tables purpose-built for this project's most-used depth models,
  a conservative option anchored to the original iw3 author's own tested values,
  and several experimental options for side-by-side comparison). Every table is
  fully editable and remembers your changes.
- A one-click **"3DECKER Preferred"** button in the toolbar applies this project's
  own confirmed-best combination of settings across depth, stability, and
  smoothing at once, for anyone who wants a strong starting point without tuning
  each field by hand.
- The **Automated Scene Batch** pipeline (a separate, fully hands-off mode) splits
  a whole movie into individual scenes, converts each one independently with a
  genuinely fresh start (so problems in one scene can't leak into the next), and
  joins everything back together with the original audio re-attached.

---

## Frame Smoothing (RIFE)

**What RIFE does:** RIFE is a separate AI model that creates brand-new,
genuinely synthesized in-between frames (not simple duplication or crossfading),
so motion looks smoother at a higher frame rate — for example, taking a 24fps
movie up to 48fps.

- Available both as an **optional step in the main conversion** and as a
  **standalone tool** you can run afterward on a video you already converted, so
  you don't have to redo the whole conversion just to add smoother motion.
- Choose a simple **2x / 3x / 4x** frame-rate multiplier, or an **exact target
  frame rate** of your choosing (for example, matching a specific display's
  refresh rate).
- Two quality tiers are available — a full-accuracy model and a faster, lighter
  one — with weights downloaded automatically the first time you use them.
- A known, accepted trade-off: RIFE processes the finished, combined stereo
  picture (both eyes already packed together), so it never causes left/right eye
  desync, but it also can't "see" each eye separately.

---

## Dolby Vision & HDR

- The main conversion pipeline can **preserve Dolby Vision and HDR10+ metadata**
  end to end — extracting it from your original source before conversion and
  re-injecting it into the finished 3D output afterward.
- A **standalone Retroactive HDR/DV Reinjection tool** lets you add Dolby
  Vision/HDR10+ metadata onto a video you already converted without Dolby Vision
  turned on, without having to redo the conversion.
- **RIFE and Dolby Vision now work together.** For a while, RIFE-interpolated
  video couldn't carry Dolby Vision at all (RIFE's synthetic in-between frames
  have no metadata of their own). This is now solved with a two-step retroactive
  workflow: RIFE writes a small file recording which frames are real and which
  are synthetic, and the reinjection tool uses it to correctly duplicate the
  right metadata onto the new frames. This was tested end-to-end on real Dolby
  Vision movie footage and confirmed correct, frame by frame. Note: HDR10+
  metadata specifically is not carried through this RIFE path today, only Dolby
  Vision; and RIFE and Dolby Vision preservation still can't both happen within
  the *same* single conversion pass — the retroactive two-step workflow is
  required.
- Several real reliability issues with Dolby Vision injection (files that were
  correctly encoded but briefly "locked" by Windows right after being written,
  causing an occasional false failure) were tracked down and fixed.

---

## Subtitles

- A standalone **Add Subtitle Track** tool mixes a subtitle file into an
  already-converted 3D video as a normal, selectable subtitle track — no need to
  re-run the conversion.
- A standalone **Search Subtitles** tool searches and downloads matching
  subtitles from OpenSubtitles directly, by your original source file or by
  title, and hands the result straight to the Add Subtitle Track tool.
- Subtitles are positioned to display correctly on **external 3D players and
  TVs** by default (duplicating each subtitle line into both eye halves of the
  picture), since most output from this tool is watched outside this project's
  own player.
- Subtitle text size now automatically scales to your video's actual resolution
  — it used to render at a fixed small size that became nearly unreadable on
  high-resolution output.
- Optional trimming lets you line up subtitles sourced from a full movie with a
  shorter, trimmed clip.

---

## Audio

- A standalone **Add Audio Track** tool adds an extra audio track (for example, a
  different-language dub) to an already-converted video, with optional trimming
  if the audio source covers more content than the video.

---

## Sharpening

- A new **Sharpen** filter adds a subtle, edge-aware detail boost to the
  finished 3D picture. It's designed to avoid amplifying film grain or noise —
  it specifically targets real edges and texture, not random speckle.
- Available both as an **in-pipeline option** during conversion and as a
  **standalone tool** for videos you've already converted.

---

## Upscaling

- An optional **automatic waifu2x upscale** can run right after conversion,
  specifically designed for 3D video: it splits the video into its two eye
  views, upscales each one independently (so detail doesn't blur across the
  seam between eyes), smooths the result over time to avoid flicker at very
  high resolutions, and recombines everything at an exact target resolution —
  useful for pushing a conversion up to 4K or 8K.

---

## GUI Improvements

- The app was rebranded **"3DECKER,"** with its own accent color theme, and all
  110+ settings were reorganized from one giant wall of controls into clearly
  labeled tabs (Stereo Generation, Dual-Pass Depth Blend, Video Filter, Video
  Decoding, Video Encoding, Processor, and Standalone Tools).
- A **Layout** option lets you switch between the tabbed view and one long
  scrolling single page, live, without restarting the app.
- A **UI Zoom** control scales the whole app's text and controls larger or
  smaller, independent of your Windows display scaling.
- **Quick Preset** buttons ("Movie," "Action," and "3DECKER Preferred") apply a
  full, tested combination of settings in one click.
- A **Compare Presets** tool renders the same short clip with two or more of
  your saved presets and joins the results back-to-back into one video, so you
  can directly compare the look of different settings.
- The progress bar now shows real step-by-step status (which stage is running,
  elapsed time, speed, and estimated time remaining) instead of one
  undifferentiated bar, and the window can no longer get stuck positioned
  off-screen.
- **The toolbar and the Start/Suspend/Cancel row now wrap onto extra rows
  instead of getting cut off** when the window is narrower than their usual
  width, and the window itself can be dragged much narrower than before —
  down to about 300px wide instead of needing over 640px, so it fits into a
  small corner of your screen without hiding any button.
- Two separate update buttons — **"Check for 3DECKER Updates"** and **"Check for
  Nagadomi Updates"** — let you see what's new from either project without changing
  anything, each with its own **"Install Update Now"** button right on the results
  screen to actually apply it (packages, downloaded models, and source code
  together) — with a confirmation prompt first, and an automatic safety backup of
  any of your own unsaved customizations before it runs. The app also checks
  quietly in the background when you open it and lets you know if a 3DECKER update
  is available, with no popup at all if you're already up to date.
- Every standalone tool's output log now has its own **Clear** button.
- A standalone **Retroactively Tag MKV as 3D** tool writes the correct 3D
  metadata into an already-converted file, so 3D-aware players and TVs (VLC,
  Kodi, many smart TVs) can automatically detect and display it correctly
  instead of you having to select 3D mode by hand.
- **Every setting's title now shows a tooltip on hover, not just its input
  box.** Previously you had to hover exactly over the dropdown, checkbox, or
  slider itself to see an explanation; now hovering the label text next to it
  works too. All 87 setting labels in this app now have a tooltip.
- A new **"What's New"** button, next to the update-check buttons, shows this
  changelog right inside the app — read-only, no download or network check
  involved, just a quick way to see what's changed without leaving the app.

---

## Bug Fixes

- **Auto Resume now warns you when it can't find a matching checkpoint**,
  instead of silently starting your conversion over from scratch. If a
  conversion was interrupted and you change a setting (like Depth
  Anti-aliasing or Object Stability) before resuming, the app previously had
  no way to tell you it couldn't find your earlier progress — it just quietly
  began again from the beginning. Now it tells you exactly what it found and
  what changed, so you can put the setting back and actually resume instead
  of losing real, sometimes hours of, work without knowing it.
- **Fixed GPU memory not releasing after a conversion finishes.** Two
  separate memory problems were tracked down and fixed: dedicated GPU memory
  ("VRAM") that stayed pinned at the same usage until you closed the whole
  app, and a much larger, separate pool of "shared" GPU memory that grew
  directly with your Flicker Reduction Buffer setting and never came back
  down — confirmed on a real 30-second clip, this dropped from over 20GB
  stuck-forever down to under 100MB right after the fix. Both now release
  automatically when a job finishes, with nothing you need to turn on.
- **Fixed torch.compile silently failing to check on** when the Device
  dropdown was set to "All CUDA Device" — it now explains why instead of
  just not responding.
- **Fixed a false "Error" report during updates.** "Install Update Now"
  could report failure and stop partway through even when the update had
  actually succeeded, so packages and models would never get refreshed as a
  result. It now correctly recognizes success in that situation.
- **Fixed a confusing "Press any key to continue" message** left over at the
  end of a successful update that did nothing no matter what you pressed —
  the update had already finished; only "Close" ever worked. That message is
  gone now.
- **Fixed the 3 optional Aether inpainting models never appearing** for any
  install that was originally set up before they were added — running an
  update now registers them automatically instead of requiring a fresh
  install.
- **Fixed a crash when using torch.compile** (a performance-optimization
  option) on some systems — it now fails gracefully with a clear on-screen
  explanation and the conversion continues (just without that speed boost)
  instead of crashing the whole app or the whole conversion.
- **Fixed a real freeze/hang bug** where certain combinations of settings
  (a specific rendering method, multiple worker threads, and the automatic
  scene-length smoothing feature together) could cause a conversion to stall
  forever at 0% with no error message.
- **Fixed subtitle text rendering too small** to comfortably read at high
  video resolutions.
- Fixed several scene-detection caching bugs that could cause incorrect
  behavior on a resumed or re-run job.

---

## Ideas We Tried and Didn't Keep

Not everything that got built stayed. In the interest of being transparent:

- A contrast-boosting step (CLAHE) for depth refinement was built and tested,
  then dropped — it measurably increased noise instead of improving detail.
- Reverse-engineering a competing 3D conversion tool's internals was
  considered and explicitly declined; where a similar *idea* existed in a
  competitor, this project built its own independent version rather than
  copying anything.
- A couple of small visual experiments (an animated "still working" progress
  bar, an accent-colored progress fill) were tried and reverted after testing
  showed they didn't render correctly on this app's actual display setup.
- A Single Page layout experiment (columns automatically rearranging as you
  resize the window narrower, instead of staying a fixed 4-column grid) was
  built, tested at several window sizes, and looked correct in that testing —
  but real day-to-day use showed it could end up hiding part of the settings.
  Reverted back to the reliable fixed 4-column layout rather than leave a
  half-fixed version in place.
