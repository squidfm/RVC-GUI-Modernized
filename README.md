## What's new in the GUI

* **“Max quality (slower)”** checkbox, on by default. It does four things:
  * Runs everything in full precision.
  * Merges the RMVPE and crepe pitch trackers. Where they agree, it averages them for steadier pitch. Where one slips an octave, it takes the one that fits the surrounding pitch.
  * Makes the index search look through 64 clusters instead of 1.
  * Gives each chunk 4 seconds of context on each side, and converts anything under 100 seconds in one piece.
* **“Protect consonants/breaths”** slider, default 0.33. This is the upstream RVC feature that stops s/t/k sounds and breaths from going metallic.
* **“Volume envelope mix”** slider, default 1.0, which means off. Lower values make the output follow the input’s loudness dynamics. This one is a matter of taste, so it’s not part of Max quality.
* **Clipping guard**. Loud outputs are turned down slightly instead of clipping when saved.
* **Faster batch runs**. The index file and the RMVPE model now load once instead of for every line.


Further Plan is to overhaul how octaves are done. A male voice can shift high and low throughout a song. We already got through with the targeted hz. So now a Male Baritone being converted to female is actually convincing and doesnt sound bad anymore. That is something that comes with the update.

I also intend to advance the technology to finally get around Harmonics, Autotune, Multiple singers and reverb and echo. Because RVC still struggles with such. Which by the standards of AI today is unacceptable.
We will research and find a way to include fiixes on these once and for all and eliminate those problems.
They are old problems. Look at LLM and Image Generation. Meanwhile Voice Conversion is still stuck at the same level as it had been since 2024.
