# voice-engine

Give the engine a recording of a voice. The engine does not train for the voice, and you can use the voice after less than 1 second. Then speak into the microphone. The engine plays your words in that voice with a delay of approximately 0.17 seconds. One minute of speech is sufficient, and more recordings give a closer voice.

The engine runs on a laptop CPU. It does not use a GPU, a server, or an account. All parts are free (see [NOTICE](NOTICE)).

Use only a voice that you have permission to use.

## Quick start for Windows

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), [Git](https://git-scm.com/download/win) and [FFmpeg](https://ffmpeg.org/download.html). Make sure all three are on PATH. uv can install Python 3.12 automatically.
2. Choose **Code → Download ZIP** on GitHub and extract the folder to a writable location.
3. Double-click **Start.cmd**. Keep the console open while it downloads dependencies and prepares four models. Allow several GB of free space for temporary files and caches.
4. Plug in headphones, drag **example - voice A.mp3** into the window, select your microphone and output, and click the voice to try it. Press **Esc** to stop.

Use **Start.cmd** again for later sessions. If setup fails, check the console message and rerun it. To rebuild all models, rename the models folder and run the launcher again. Keep your own recordings outside the repository.

## Requirements

- Windows 10 or 11, 64-bit. The audio code uses WASAPI.
- Python 3.12 and [uv](https://docs.astral.sh/uv/).
- `ffmpeg` and `git` on the PATH.
- Headphones. With loudspeakers, the microphone hears the converted voice.
- 3 GB of free disk space.

## Manual installation

```
uv sync
uv run python tools/fetch_models.py
uv run tools/export_onnx.py --upstream models/_upstream/MeanVC2 --weights models/_upstream/weights --variant fast --out models/fast
uv run tools/export_onnx.py --upstream models/_upstream/MeanVC2 --weights models/_upstream/weights --variant balanced --out models/balanced
uv run tools/export_onnx.py --upstream models/_upstream/MeanVC2 --weights models/_upstream/weights --variant rich --out models/rich
uv run tools/export_onnx.py --upstream models/_upstream/MeanVC2 --weights models/_upstream/weights --variant clear --out models/clear
```

`fetch_models.py` downloads 1.0 GB and compares each file with a pinned SHA-256. `export_onnx.py` changes the PyTorch models to ONNX and compares each result with the original model. You do these steps one time.

## Use

### The window

`python tools/make_shortcut.py` puts the shortcut `Voice Engine` on the desktop. With a folder as the argument, the shortcut goes into that folder. Start the program with the shortcut, or with `uv run voice-app`.

1. Drop the recordings of one voice on the window. You can also drop them on the shortcut. All types of audio and video files are permitted, for example MP3, M4A, WAV, OPUS, AMR, and the voice messages of Signal or WhatsApp. A folder gives all the audio and video files in it.
2. The voice is in the list after less than 1 second, and you can use it immediately. It gets the name of the first file. The engine continues to listen to the recordings, and the voice becomes closer during the subsequent 7 to 10 seconds.
3. Select the microphone and the output. If the microphone is far from your mouth, for example the microphone of a laptop, set the check box "Remove the echo of the room".
4. Click the voice. The voice gets the check mark, and the engine is live. Speak.
5. Click the voice again to remove the check mark. You have your voice back. The Stop button and the Esc key do the same.

The output "All programs" is there when [VB-CABLE](https://vb-audio.com/Cable/) is installed (free). With this output, the voice is the default microphone of Windows while a voice has the check mark. Each program that uses the default microphone gets the voice, for example a call or a recorder. You do not hear the voice.

When the check mark goes, or when the window closes, Windows gets its microphone back. A program that names a different microphone does not change: select `CABLE Output` as the microphone in that program.

To hear the voice, select your headphones as the output.

Five example files are in this folder for a first try:

| File | Contents |
|---|---|
| `example - voice A.mp3` | 92 seconds of speech of one person with a high voice |
| `example - voice B.mp3` | 68 seconds of speech of one person with a low voice |
| `example - speech to convert.mp3` | 22 seconds of speech of a third person |
| `example - result in voice A.mp3` | What the engine made from `example - speech to convert.mp3` with voice A |
| `example - result in voice B.mp3` | The same speech with voice B |

Drop `example - voice A.mp3` on the window. Then drop `example - speech to convert.mp3` on section 3 and press Play. The two results come from the quality setting "Fastest".

Other functions of the window:

- **Record a test.** The program records your speech for 30 seconds at most. Then it plays the recording in the selected voice. The name of the selected voice is in bold. This function is also correct with loudspeakers, because the microphone is off while the voice plays.
- **Record a test while a voice is live.** The button then records the live voice, which is the sound that the other programs get. Press the button again, and you hear the recording. The voice stays live while the recording plays, so use headphones.
- **Convert a recording.** Drop a file of speech on section 3. The program saves `<file name> (<voice>).wav` adjacent to the file. Play lets you hear the result.
- **More voices.** Each drop makes one voice, so drop all the recordings of one person together. Each voice in section 1 has a check box. A click on a different voice moves the check mark, and the change is immediate while you speak.
- **The button with three dots** adds recordings to the selected voice, changes its name, or deletes it. The recordings stay where they are. It also makes a trained copy of the voice, and it has the switch "Train each new voice" (refer to "A trained copy of a voice").
- **Quality** selects the variant (see the table of variants below).
- **The link at the bottom** gives the steps to send the voice to all programs.

The window and the commands use the same voices. All the voices are in the folder `voices`.

The window writes errors to the file `voices/.app.log`. It also writes one line when live conversion stops. The line gives the number of breaks in the sound, the longest compute time for a block, and the highest microphone level.

### The commands

Speak with the voice of a clip, or of a folder of clips:

```
uv run voice live path/to/clip.mp3
uv run voice live path/to/folder
```

The first run of a one-minute clip takes approximately 7 seconds to make the voice profile. Subsequent runs start in 1 to 2 seconds. Press Ctrl+C to stop.

Other commands:

| Command | Function |
|---|---|
| `voice enroll a.mp3 b.mp3 folder --name anna` | Make the profile `anna` from all the files that you give. A folder gives all the audio and video files in it and below it. |
| `voice live anna` | Speak with the profile `anna`. |
| `voice live anna --exclusive` | Take the output device also for this program only. This removes 18 ms of delay, but no other program can play sound on that device. |
| `voice live anna --shared` | Let other programs use the microphone at the same time. This adds 18 ms of delay. |
| `voice live anna --input 18 --output 14` | Select the devices. |
| `voice live anna --echo-filter` | Remove the echo of the room. Use this option for a microphone that is far from your mouth. This adds 24 ms of delay. |
| `voice devices` | Show the device numbers. |
| `voice live anna --new-speaker` | Forget the stored measurement of the voice at the microphone. Use this option when a different person speaks. |
| `voice convert anna in.wav out.wav` | Convert a recorded file. The engine reads the full file first, so the content shift is complete from the first word. |
| `voice bench` | Measure the speed of the models on this computer. |

`live`, `convert`, and `bench` accept these options:

| Option | Function |
|---|---|
| `--variant rich` | Select a variant (see the table below). |
| `--wait` | Wait for the look-ahead audio and do not predict it. This adds 30 to 50 ms of delay. |
| `--steps 1` | Use one decoder step for each block. |
| `--fp32` | Use the full-precision models. |

`live` and `convert` also accept `--strength`. The value sets how hard the decoder moves to the target voice. The default is 1.45, and 1.0 is the value of the upstream models.

### The recordings of the voice

- Use speech of one person, with no music. If a recording has a second person, the engine keeps the person who speaks the most (refer to "A clip with two persons"). FFmpeg reads the files, so all types of audio and video files are permitted. In a folder, the engine finds these files by their names or by their first bytes.
- Give all the recordings that you have. The engine removes the long pauses, cuts the speech into segments, and makes the profile from the segments.
- Recordings from different days help more than one long recording. A voice changes from day to day, and so does the microphone. The profile is then the mean of more conditions.
- Each file gives an equal share of the segments, from locations spread across its length. The limit is 100 segments (approximately 13 minutes of speech), because more segments do not change the profile.
- The profile also keeps the mean content feature of the voice, from 40 segments at most. The content shift uses this mean (refer to "How it works"). The mean is accurate only with minutes of speech, which is one more reason to give all the recordings.
- A recording from a telephone or a messenger has a different balance of low and high frequencies. The engine corrects this difference before it makes the profile (refer to "How it works"). A voice that was made before this correction does not have it: add the voice again from its files.
- A quiet recording is as good as a loud recording. The engine sets the level before it measures the speech. A voice from a quiet recording that was made before this step is less accurate: add the voice again from its files.
- The engine prints a consistency figure. Clean recordings of one person gave 0.87 to 0.94. A clip with 9 seconds of a second voice gave 0.88 where the clean clip gave 0.92. A segment that is far from the others (a different voice, music) is not used.

The effect of more audio, measured for the `fast` variant. The voice match is against a recording session of the target person that the profile did not get. That makes these figures lower than the figures in the table of variants. The figures come from one speaker model and from the engine before the sharper output and the content shift:

| Audio for the profile | Voice match |
|---|---|
| The first 60 seconds of one recording | 0.657 |
| The first 3 minutes | 0.668 |
| All 5 minutes, from 1 or 2 recordings | 0.682 |
| 60 seconds, as 8 segments spread across the 5 minutes | 0.684 |
| Real speech of the target person from the other sessions | 0.770 |

The location of the speech is more important than its quantity. The gain was different for each voice: three of the four voices gained 0.03 to 0.08, and one lost 0.03.

### A clip with two persons

A recording can contain a second person, for example in a conversation. The engine then makes the voice of the person who speaks the most.

The engine examines a recording when one of its segments is far from the others (a cosine below 0.80 to the median segment). It cuts the speech into windows of 2 seconds and measures each window. Then it puts the windows into two groups. If the groups are two voices (a cosine below 0.45 between the group means), the engine keeps the larger group. The profile, the mean content feature, and the trained copy use only the speech of that group. A group with less than 6% of the windows is noise, and the recording does not change.

The window and the command `voice enroll` show how many seconds of a second person the engine removed.

A test mixed the 60-second clip of each of 15 persons with speech of one other person. The figures are cosines between the profile from the mixed clip and a profile from a clean clip:

| Second person in the clip | To the person, before | To the person, now | To the second person, before | To the second person, now |
|---|---|---|---|---|
| 15% of the speech, turns of 1.5 to 4 seconds | 0.990 | 0.995 | 0.071 | 0.034 |
| 30%, turns of 2 to 5 seconds | 0.941 | 0.990 | 0.233 | 0.037 |
| 30%, turns of 5 to 12 seconds | 0.981 | 0.997 | 0.109 | 0.030 |
| 45%, turns of 2 to 5 seconds | 0.766 | 0.870 | 0.493 | 0.154 |

With 30%, the lowest figure of the 15 persons increased from 0.880 to 0.966. With 45%, the profile was the person for 13 of the 15 clips (0.98 or more). For the other 2 clips it was the second person. One real recording of a conversation had two persons with equal shares, and the engine kept the other person. If the engine keeps the incorrect person, give a recording where the person speaks more.

With more than one recording, the engine first looks at the recordings before the recording with two persons. If some of them have one person, the engine keeps that person. So put a recording with only the person at the start of the files that you give.

The clips with 30% and short turns also made voices for conversions (15 persons, 90 conversions for each figure). The voice match was 0.664 before and 0.706 now. The voices from the clean clips gave 0.708. The match with the speaker decreased from 0.180 to 0.163.

Clean clips stay the same. For 1 of the 15 clean clips, the engine removed approximately 4 seconds of speech. The profile of that clip had a cosine of 0.997 to its earlier profile. A clip with a second person needs more time, because the engine measures each window. A mixed clip of 83 seconds needed 16 seconds, and a clean clip of 59 seconds needed 7 seconds.

### How fast a new voice is ready

The engine does not train for a new voice. A speaker encoder measures the voice, and the decoder uses that measurement immediately. The window gives you the voice in steps. Each step replaces the voice, also while you speak with it:

| Time after the drop | Speech in the profile | Voice match | Word errors |
|---|---|---|---|
| 0.6 to 0.7 seconds | 8 seconds | 0.629 | 24.4% |
| 2.4 to 2.8 seconds | 3 segments (approximately 23 seconds) | 0.661 | 23.9% |
| 7 to 10 seconds | All the speech (60 seconds in this test) | 0.679 | 23.3% |

The times are for this laptop and for recordings with 60 to 92 seconds of speech. The voice match is for 12 persons that the engine did not know, 6 male and 6 female. They had the accents of England, Scotland, Ireland, Canada, Brazil, Spain, France, the Czech Republic, the Netherlands, Finland, and Romania. Six other persons spoke the words (72 conversions for each line). The differences between the word error figures are in the spread of the measurement. A first profile from 5 seconds of speech was ready 0.2 seconds earlier and gave 0.600.

The last step has the mean content feature of the voice for the selected variant (refer to "How it works"). The engine then measures this mean for the other variants. All the work is complete after 14 to 20 seconds. Before this change, a new voice was usable only at the end of all the work, after 22 to 33 seconds.

The window loads the speaker encoder when it starts, when files come above the window, and when the file dialog opens. The encoder uses approximately 400 MB of memory. The window releases it after 20 seconds, or when the voice is complete. If the encoder is not in the memory, the first step takes 1.1 seconds more.

A live session continues while the engine makes a new voice. In a test with `clear`, the live sound had no breaks during this work (two runs of 20 seconds).

The commands `voice enroll` and `voice live` make the complete profile before they continue.

### A trained copy of a voice

The engine can train its decoder on the recordings of one voice. The result is a second voice with the name `<voice> (trained)`. The first voice does not change, so you can select one and then the other and compare them.

With 60 seconds of speech, the training takes approximately 4 minutes, or 5 minutes while the live voice is on. With 100 seconds of speech, it has more steps and takes approximately 5 minutes.

The window starts the training of a new voice when the voice is complete. The recordings must have 9 seconds of speech or more. You can use the voice during this time, also as the live voice. When the copy is ready, the window selects it. The switch "Train each new voice" is below the button with three dots, and it is on at the start.

If you give a new voice during a training that the window started, the window stops the training and makes the new voice. The voice of the stopped training has no trained copy. The steps below make one.

During a training with a live voice, the tool does not use the performance cores of the processor, because the live voice uses them. In tests on this laptop, the live voice had no breaks during three complete trainings (220 to 300 seconds). When the tool used all the cores, the live voice had 3 breaks in 260 seconds.

To make a trained copy of a voice that has none:

1. Select the voice. Its name is in bold.
2. Click the button with three dots, then "Make a trained copy…".
3. Wait until the window shows that the voice is ready. The first time, the training downloads PyTorch (200 MB).

The command is `uv run tools/train_voice.py "<voice>"`.

The same steps make a trained copy again, and the new copy replaces the old copy. A copy from an earlier version of the tool does not have the changes of the later versions.

A trained copy is nearer to the voice in the recordings. A test used 11 persons that the engine did not know, each with 60 seconds of speech. The persons had the accents of England, Scotland, Ireland, Canada, Brazil, Spain, France, the Czech Republic, the Netherlands, and Finland. Six other persons spoke the words (66 conversions for each line):

| Voice | Voice match | Male voices | Female voices | Match with the speaker | Word errors | Sound quality |
|---|---|---|---|---|---|---|
| The voice | 0.682 | 0.672 | 0.694 | 0.169 | 22.7% | 4.59 |
| Its trained copy | 0.751 | 0.752 | 0.750 | 0.171 | 24.3% | 4.54 |

The match with the speaker is the voice match between the output and the person who speaks. It shows how much of the voice of the speaker stays in the output. The training does not increase it. Real speech of a person has a voice match of 0.86 with other speech of that person.

The word errors are high in this test because two of the six speakers have a strong accent (refer to "Limits"). This test used the tool before it had the examples from other voices.

A second test used 15 persons from a random selection, each with a different accent label. Each person had 60 seconds of speech, and one person had 40 seconds. The same six persons spoke the words (90 conversions for each line):

| Voice | Voice match | Match with the speaker | Word errors | Sound quality |
|---|---|---|---|---|
| The voice | 0.708 | 0.159 | 23.0% | 4.72 |
| A copy from a training on the recordings only | 0.758 | 0.175 | 23.3% | 4.52 |
| Its trained copy | 0.763 | 0.160 | 24.0% | 4.55 |

The trained copy was nearer for each of the 15 persons:

| Accent label of the person | The voice | Its trained copy |
|---|---|---|
| Irish | 0.76 | 0.85 |
| American | 0.77 | 0.83 |
| Scottish | 0.77 | 0.81 |
| South African | 0.74 | 0.81 |
| Mainstream US | 0.71 | 0.79 |
| English | 0.72 | 0.79 |
| Latin American | 0.69 | 0.78 |
| Kenyan | 0.72 | 0.76 |
| Irish English | 0.70 | 0.74 |
| Southern British | 0.72 | 0.74 |
| German | 0.69 | 0.73 |
| Spanish | 0.69 | 0.73 |
| Czech | 0.64 | 0.72 |
| Italian | 0.65 | 0.69 |
| Not known | 0.66 | 0.68 |

Eight of the 15 trained copies have a voice match of 0.75 or more. The other seven are between 0.68 and 0.74. With more speech, 12 of the 15 have 0.75 or more (refer to the test with more speech below). Real speech of these persons has a voice match of 0.88 with other speech of the same person (0.82 to 0.94).

The voice match is a mean for six speakers. It is lower for a speaker who speaks differently from the person. The engine keeps the rhythm, the melody, and the accent of the speaker. The clean studio recordings gave 0.82 as a group. The recordings of conversations and of videos gave 0.74.

A check shows where the difference to real speech comes from. It used 10 seconds of speech of each of the 15 persons that the training did not get. The real speech gave 0.849 against the same reference. That speech through the trained copy gave 0.796, and the six other speakers through the trained copy gave 0.763. So the decoder loses 0.053, and a different speaker loses 0.033 more. A later check found that most of the first loss comes from the vocoder (refer to "Changes that gave no gain").

For two of the 15 persons, the real 10 seconds gave 0.71 and 0.72. For these two persons, a figure of 0.75 is more than their own speech gives in this check.

One recording in this test contained two persons, and its voice had a match of 0.55. Real speech of the person had the same figure, which showed the cause. The table uses a part of the recording that has only one person. The two persons of that recording speak for equal times, so the engine cannot know which person you want (refer to "A clip with two persons").

The tool reads at most 3 minutes of the recordings and removes their noise with GTCRN. Then the engine speaks the recordings in six other voices, at most 6 minutes of speech in total. The tool trains all the weights of the decoder with the loss function of MeanVC2 and a guidance of 3. The number of steps is 2 for each second of speech, with 120 as the minimum and 200 as the maximum. At the end, it keeps 60% of the change of each weight.

A trained copy is for one variant, the variant in the Quality box at the time of the training. With a different variant, the copy uses the standard decoder.

The six other voices make the training nearer to live use. In live use, the words come from a different person. The decoder gets the words as content features, and these features keep a part of the voice of the speaker. With 60 seconds of recordings, one training example in seven has the speech of the person. The other examples have the words from one of the other voices, with the sound of the person as the result.

In the test with 15 persons, these examples decreased the match with the speaker from 0.175 to 0.160. The 95% interval of this difference is 0.010 to 0.019. The voice match increased by 0.005 (0.001 to 0.009), and 11 of the 15 persons had a gain. The six voices are speakers of VCTK. The tool has their voice vectors, not their recordings.

The part of the weight change that the tool keeps sets the balance between the voice match and the sound quality. A test with 6 other persons (36 conversions for each line) gave these figures:

| Training | Voice match | Word errors | Sound quality |
|---|---|---|---|
| No training | 0.640 | 24.0% | 4.57 |
| 40 steps, all of the change | 0.722 | 27.8% | 4.21 |
| 120 steps, all of the change | 0.741 | 26.9% | 4.22 |
| 120 steps, 75% of the change | 0.740 | 25.5% | 4.44 |
| 120 steps, 60% of the change | 0.730 | 28.5% | 4.56 |
| 120 steps, 50% of the change | 0.719 | 25.7% | 4.60 |

The word errors of this small test change by 2 to 3 points between runs. With the 11 persons of the first table, 75% of the change gave 0.753, 24.8%, and 4.43. The earlier tool (40 steps, all of the change) gave 0.740, 25.7%, and 4.33 there.

More speech gives a closer trained copy, and the tool then trains for more steps. For the closest copy, give 100 seconds of speech or more.

A test with 5 of the 15 persons added 38 to 45 seconds of speech to the 60 seconds (30 conversions for each line):

| Voice from 100 seconds | Voice match | Word errors | Sound quality |
|---|---|---|---|
| The voice | 0.697 | 23.8% | 4.74 |
| A trained copy with 120 steps | 0.754 | 24.1% | 4.58 |
| Its trained copy (200 steps) | 0.766 | 22.9% | 4.55 |

With 60 seconds, the trained copies of these 5 persons gave 0.741. The 200 steps gave 0.012 more than the 120 steps (95% interval 0.007 to 0.017). With 60 seconds of speech, more steps gave no gain.

A second test used all the 15 persons. Each person had all the speech of the recording that is not in the test part. That is 68 to 105 seconds for 14 persons (90 conversions for each line):

| Voice from 68 to 105 seconds | Voice match | Match with the speaker | Word errors | Sound quality |
|---|---|---|---|---|
| The voice | 0.717 | 0.165 | 23.7% | 4.68 |
| Its trained copy | 0.778 | 0.163 | 24.1% | 4.53 |

The trained copy was nearer for each of the 15 persons. Twelve of the 15 trained copies have a voice match of 0.75 or more:

| Accent label of the person | Seconds of speech | Trained copy from 60 seconds | Trained copy from more speech |
|---|---|---|---|
| Irish | 100 | 0.850 | 0.857 |
| American | 87 | 0.835 | 0.841 |
| Scottish | 105 | 0.811 | 0.837 |
| South African | 105 | 0.808 | 0.801 |
| Mainstream US | 45 | 0.791 | 0.791 |
| English | 105 | 0.788 | 0.794 |
| Latin American | 97 | 0.778 | 0.791 |
| Kenyan | 100 | 0.764 | 0.781 |
| Irish English | 105 | 0.739 | 0.757 |
| Southern British | 95 | 0.736 | 0.760 |
| German | 68 | 0.733 | 0.723 |
| Spanish | 97 | 0.726 | 0.765 |
| Czech | 100 | 0.719 | 0.752 |
| Italian | 104 | 0.685 | 0.735 |
| Not known | 100 | 0.683 | 0.712 |

For the person with the label Mainstream US, the added 31 seconds were the speech of a second person. The line "Its trained copy" has the copy from a training on all of that speech, which gave 0.764 for this person. The tool removes the second person before the training, and its copy gave 0.791. With that copy, the mean of the 15 persons is 0.780.

A third test used 6 persons that no earlier test and no selection of a setting used. Each person had 105 seconds of speech:

| Voice from 105 seconds, 6 new persons | Voice match | Match with the speaker |
|---|---|---|
| The voice | 0.682 | 0.152 |
| Its trained copy | 0.750 | 0.145 |

The trained copies of the 6 persons had 0.66 to 0.84, and two of the 6 have 0.75 or more. Real speech of these 6 persons gave 0.83 against the same reference (0.78 to 0.93). Real speech of the 15 persons gave 0.88. In the two tests, the trained copy gets 89% to 90% of the figure that real speech of the person gets. So the trained copy gets 0.75 only when the recordings are clean and have the sound of the reference.

This test started with 9 persons. For three of them, real speech of the person had 0.53 to 0.73 against the reference. The reference of these three was not clean speech of one person, and the test does not use them.

Short recordings also give a gain. With 20 seconds of speech in the place of 60 seconds, the 6 persons gave 0.710, 27.2%, and 4.47.

With less than 20 seconds of speech, the tool keeps 40% of the weight change. A test with 5 persons used the first 10 seconds of each recording, with 9.4 to 10.0 seconds of speech (30 conversions for each line):

| Voice from 10 seconds | Voice match | Word errors | Sound quality |
|---|---|---|---|
| The voice | 0.630 | 24.0% | 4.67 |
| A copy with 60% of the change | 0.676 | 29.1% | 4.44 |
| A copy with 60% of the change and 60 steps | 0.679 | 27.0% | 4.46 |
| Its trained copy (40% of the change) | 0.665 | 25.6% | 4.59 |

With 60% of the change, the copy loses words. With 40%, the change of the word errors is in the spread of this test. Before this test, the window trained no copy for a voice with less than 20 seconds of speech.

Without training, 28 other persons (168 conversions) gave a voice match of 0.694. The figure was 0.698 for the 14 male voices and 0.690 for the 14 female voices.

### Your voice

The content shift also needs the mean content feature of your voice. `voice live` measures it while you speak. The shift is small for the first seconds and is at 90% after 20 seconds of speech (`fast`). When you stop, the engine writes the measurement to `voices/.speaker-<encoder>.npz`. The file contains 256 numbers and a count, and no audio.

The next `voice live` starts with this measurement. If a different person speaks, use `--new-speaker`.

The measurement depends on the microphone level, and the automatic input level makes that level constant. Without it, a quiet microphone (peak 0.03) moved the mean by 2.0 to 3.2, and two speakers are 3.8 to 4.5 apart. The engine does not use a file from before the automatic input level. It makes the measurement again while you speak.

Speak near the microphone. A headset or the microphone of earphones gives clearer words than the microphone of a laptop at the other side of a desk. The echo of the room is the cause, and the level is not: the engine sets the level automatically. If the microphone must be far, use the echo filter (the check box "Remove the echo of the room", or `--echo-filter`). The figures are in "How it works".

### Use the voice in other programs

To send the voice to a call or a recording program, install [VB-CABLE](https://vb-audio.com/Cable/). VB-CABLE is free, and its installation needs administrator rights.

1. Run `voice devices` and find the number of `CABLE Input`.
2. Run `voice live anna --output <that number>`.
3. In the other program, select `CABLE Output` as the microphone.

A call program compresses the sound, and many call programs also filter noise. A test sent the converted voice (`clear`, 444 words) through the Opus codec at 16 kbit/s and 32 kbit/s and through a noise filter (RNNoise). The word errors were 4.7% to 5.4%, against 5.0% with no codec and no filter. Natural speech gave 2.0% to 2.7%, against 2.3%. The quality estimate decreased by the same quantity for the converted voice and for natural speech.

## Variants

A variant selects the models and the length of the audio block that the engine collects before each model call.

| Variant | Block | Compute | Delay | Voice match | Word errors | Sound quality |
|---|---|---|---|---|---|---|
| `fast` (default) | 40 ms | 11.9 ms | 140 ms | 0.747 | 8.8% | 3.34 |
| `balanced` | 80 ms | 16.3 ms | 180 ms | 0.751 | 10.2% | 3.34 |
| `rich` | 40 ms | 13.6 ms | 220 ms | 0.766 | 7.3% | 3.38 |
| `clear` | 160 ms | 16.0 ms | 347 ms | 0.765 | 5.6% | 3.37 |
| Speech before conversion | | | | 0.13 | 2.2% | 3.41 |

- `fast` has the shortest delay. `rich` and `clear` have the best voice match. `clear` has the fewest word errors, and `rich` has 127 ms less delay than `clear`.
- Compute is the time for one block on one performance core of an Intel Core Ultra 7 255U. For `rich`, it is the mean of blocks of 4 ms and 13 ms.
- Delay is the measured time from the microphone samples to the output samples, with a clock in the place of the sound card. Two runs of `fast` gave 135 ms and 145 ms. The moment of the start changes the figure by some milliseconds.
- The sound card adds 26 ms by default: the engine takes the microphone for itself (4 ms) and shares the output device (22 ms). It adds 9 ms with `--exclusive` and 44 ms with `--shared` (built-in audio of the same laptop).
- Voice match is the cosine similarity between the output and real speech of the target person. The figure is the mean of three speaker models that the engine does not use. Real speech of the target person from a different recording session gives 0.75 to 0.84. A difference of less than 0.005 is in the spread of this measurement.
- Word errors is the error rate of a speech recognizer (Whisper base.en) on the output. A difference of less than 1 point is in the spread of this measurement. For `balanced`, one utterance that the recognizer did not follow gives 2 of the 10.2 points. With a vector length of 1.3, that utterance was correct and the figure was 8.1%.
- Sound quality is the DNSMOS estimate of the mean opinion score, on a scale of 1 to 5.

The quality figures are for 48 conversions of English speech from LibriSpeech test-clean, with 4 target voices. The profile of each voice comes from 60 seconds of one recording, and the voice match is against other speech of that recording. Each conversion starts with no stored measurement of the speaker (refer to "Your voice"). With a stored measurement, the voice match changed by -0.001 to +0.003.

These figures are from before the longer memory of the speech encoder (refer to "The word test"). The voice match, the word errors and the compute time are different now.

A harder test uses all the recordings of each voice for the profile, without one recording session. The voice match is against that session:

| Variant | Voice match | Word errors | Sound quality |
|---|---|---|---|
| `fast` | 0.707 | 8.4% | 3.33 |
| `balanced` | 0.711 | 8.2% | 3.37 |
| `rich` | 0.733 | 7.9% | 3.35 |
| `clear` | 0.735 | 5.6% | 3.36 |

`--steps 1` decreases the compute time by 2 to 3 ms. It also decreases the sound quality by 0.06 to 0.09 and the voice match by 0.020. `--steps 3` and `--steps 4` gave no better quality than the default of 2, and a voice match that is 0.003 and 0.005 lower.

## Where the delay comes from

For the `fast` variant:

| Part | Time |
|---|---|
| Block of audio that the engine collects | 40 ms |
| Look-ahead of the speech encoder | 45 ms |
| Vocoder cross-fade | 10 ms |
| Compute | 12 ms |
| Reserve in the output buffer | 20 ms |
| Sample-rate filters | 2 ms |

The sum is 129 ms, and the measurement gives 135 to 145 ms. The output buffer has no surplus: its lowest fill is approximately 10 ms. With `--wait`, the decoder waits 40 ms more for its look-ahead: the sum is 167 ms, and the measurement gives 170 ms.

The look-ahead values are part of the trained models. A change to them needs new training.

## How it works

The models come from [MeanVC2](https://github.com/ASLP-lab/MeanVC2). Audio goes through these stages at 16 kHz:

1. A speech encoder (Fast-U2++) changes your speech to content features. These features contain the words and only a small part of your voice.
2. A speaker encoder (WavLM-Large with ECAPA-TDNN) changes the recordings of the target voice to one vector of 256 values. This occurs one time for each voice.
3. A decoder (mean-flow diffusion transformer) makes mel frames from the content features and the voice vector.
4. A vocoder (Vocos) changes the mel frames to samples.

The engine adds these items to the upstream models:

- A fixed-shape decoder graph with relative positions. The upstream decoder resets its memory each 40 seconds. This decoder does not, and each decoder call is 15% faster.
- 8-bit weights for the speech encoder and the decoder. The compute time decreases by 45%.
- One inference thread on a performance core, with the Windows "Pro Audio" priority. On this CPU, the compute time decreases by 35% compared with the default thread settings.
- The `fast` variant, which calls the 160 ms speech encoder each 40 ms and uses the 40 ms decoder. MeanVC2 does not supply this pair. With the 80 ms speech encoder, the word errors were 9.1%.
- The `rich` variant, which calls the 160 ms speech encoder each 40 ms.
- A predicted look-ahead. The upstream decoder waits 40 ms for the content features that come next. This engine estimates them with one more encoder call on the audio that is there, and decodes immediately.
- A vocoder call that gets its last frame two times. The output of each block is then complete, which removes 10 ms of delay.
- An alignment of each vocoder block to the block before. Two vocoder calls give the frame that they share with different phases. A fade between the two versions made the level 2 dB lower at each joint, one time for each block. The engine moves the new block by up to 6 ms to the position where it matches the held frame, then fades. This adds no delay. The voice match increased by 0.002 to 0.012 and the sound quality by 0.03 to 0.11. The word errors did not change (paired test on 104 utterances: -0.2 and +0.3 points).
- A longer voice vector (`--strength 1.45`). A length of 1.3 increased the voice match by 0.016 to 0.017 in each variant. The longer vector goes to the decoder only. The model that makes the 32 timbre slots of the decoder gets the vector at the length that it learned with. For 8 voices, this gave 0.007 more voice match than the longer vector for the two models. With the slots at that length, 1.45 is better than 1.3. For 27 other voices, the gain was 0.004 (95% interval: 0.003 to 0.006), and 21 of the 27 voices gained. The sound quality did not change. The word errors changed by -1.1 to +0.6 points in 9 paired tests, which is in the spread.
- A voice profile that is the mean of 6 to 10 second segments. The segments come from all the files, with an equal share for each file. The first profile comes from 8 seconds of speech, so that a new voice is usable in less than 1 second (refer to "How fast a new voice is ready").
- A sharper decoder output. The decoder output is smoother across the mel bins than real speech. For each bin, the engine adds 0.6 times the difference between the bin and the mean of the bin and its two neighbors. Measured with three speaker models: the voice match increased by 0.013 for the 4 voices that selected the amount (0.683 to 0.696), and by 0.004 for 12 other voices. The word errors and the quality estimate did not become worse. The vocoder is a part of the cause: with real mel input it gets 0.744, and 0.748 with the sharper input.
- A content shift. The content features keep a part of your voice: the mean feature of one utterance identified the speaker for 81 of 112 utterances of 8 speakers. The decoder learned with content features from the target's own speech. The engine measures the mean content feature of the target voice from its recordings, and the mean content feature of your voice while you speak. It adds the difference to each content feature. Measured with the sharper output, when the engine knew your voice from 60 seconds of speech: the voice match increased by 0.006 for the 4 voices of the development and by 0.005 for 12 other voices. The two means are accurate only after minutes of speech (error 3.5 after 10 seconds, 1.0 after 60 seconds, against a distance of 4.7 between speakers).
- Two limits on the content shift. A voice from little speech gets less shift (half at 30 seconds of speech), because its mean content feature is not accurate. The shift is also not larger than 5.0, which is the largest distance between the means of two of 8 speakers. One messenger clip of 20 seconds had a mean that was 7.2 from the centre of these speakers. With no shift, that voice had a quality estimate of 4.55 and 4.8% word errors. The full shift gave 4.28 and 7.7%, and the shift with the limits gives 4.46 and 5.9%.
- A live loop with three threads, an output reserve that adapts to dropouts, and removal of surplus delay in speech pauses.
- An equalizer for the recordings of the voice. The speaker encoder hears the frequency balance of a recording as a part of the voice, and the converted speech gets it too. For each file, the engine compares the long-term spectrum of the speech with the mean spectrum of 34 voices. It removes the difference with one fixed filter for the file. The speech of the voice is the only audio that gets this filter.

A first test compared no equalizer with an equalizer that removes half of the difference. It used clips of 20 seconds, 8 voices and 32 conversions for each figure. These voices are not the 4 voices that selected the amount:

| Clip of the voice | Voice match, no equalizer | Voice match, half of the difference |
|---|---|---|
| Clean | 0.701 | 0.707 |
| With the frequency balance of a messenger recording and its AAC codec | 0.684 | 0.696 |
| From a dull microphone (-5 dB for each octave above 1 kHz), with AAC | 0.691 | 0.704 |

The quality estimate of NISQA for the messenger case increased from 4.46 to 4.56. For one real messenger recording, it increased from 4.39 to 4.52.

A second test compared half of the difference with all of it (`clear`, 16 voices, 64 conversions for each figure). The engine removes all of it:

| Clip of the voice | Half: voice match | Half: NISQA | All: voice match | All: NISQA |
|---|---|---|---|---|
| Clean | 0.719 | 4.73 | 0.718 | 4.76 |
| Messenger recording, with AAC | 0.705 | 4.70 | 0.709 | 4.74 |
| Dull microphone, with AAC | 0.703 | 4.67 | 0.706 | 4.71 |

For the real messenger recording (21 seconds), NISQA increased from 4.51 to 4.62. Its word errors decreased from 5.6% to 4.7% (444 words). An amount that follows the size of the difference gave no more than the full amount. A voice from before this change gets the new equalizer when you add its recordings again.

- A gate for the speech pauses. The models make sound from all that the microphone gets. A test used room noise 35 dB below the speech. The output in a pause was 21 dB below the converted speech with `clear` and 11 dB with `fast`. You hear this as a robot sound between the words. The gate measures the microphone level each 10 ms and estimates the noise level. When you do not speak, it decreases the output by 30 dB. It opens 40 ms before the speech and stays open for 250 ms after the speech.

The gate was measured with `clear`, 18 utterances, and pink noise on the microphone:

- The output in a pause became 30 dB quieter (13 dB below the speech without the gate, 43 dB with the gate).
- The word errors did not change for clean speech (7.0% and 7.0%) and for noise 12 dB below the speech (18.3% and 18.3%). Noise at 20 dB gave 13.0% and 13.6%, a difference of 2 words.
- The speech kept 99.9% or more of its energy.
- `Converter(..., gate=False)` gives the output without the gate.

A short loud sound does not move the speech level of the gate far. The level goes up by 1 dB or less each 10 ms. An earlier version used the plain peak. A test put one bump of 50 ms on the microphone, 28 dB above quiet speech. The gate then closed on the speech after the bump.

The quality estimate of NISQA for 18 utterances was 3.42, against 4.89 without the bump. With the limit, it is 4.81 for a bump before the speech and 4.84 for a bump in the speech.

- An automatic input level. The speech encoder is less accurate when the microphone is quiet. The engine measures the speech level of the microphone. It then increases the sound for the models to the level of speech that has a sample peak of 0.3. The gain is 1 or more, and 30 (30 dB) at most. It goes up by 20 dB each second at most, and it stays the same in a pause. The level of the output does not change, because the models give the same output level for all input levels.

The automatic input level was measured with `clear`, clean speech, 18 utterances and 444 words:

| Sample peak of the microphone | Word errors, fixed level | Word errors, automatic level |
|---|---|---|
| 0.9 | 4.7% | 4.7% |
| 0.3 | 5.0% | 5.2% |
| 0.1 | 5.4% | 5.4% |
| 0.03 | 6.8% | 5.0% |
| 0.01 | 7.7% | 5.4% |
| 0.003 | 38.1% | 5.6% |

- For the peak of 0.003, the quality estimate of NISQA increased from 4.37 to 4.84.
- With noise 15 dB below the speech (30 utterances, 680 words), the automatic level gave no gain in word errors. The figures are 12.6% and 12.5% for a peak of 0.1. They are 10.9% and 12.4% for 0.03, and 9.7% and 10.3% for 0.01. NISQA increased there, from 4.62 to 4.73 and from 4.58 to 4.77.
- After a bump on the microphone, the word errors for quiet speech are 6.3% with the automatic level and 9.2% without it.
- The engine measures the speech of a voice at the same level. For a quiet recording, the mean content frame moves by 1.0 (peak of 0.1) to 4.5 (peak of 0.01) without this step.
- The engine keeps the speech level of your microphone in `voices/.speaker-<encoder>.npz`. The next session starts with the gain for that level. Before, the gain was 1 for the first 0.3 seconds of speech, and then it went up slowly. For a peak of 0.01 (30 utterances, 680 words), the word errors in the first quarter of each utterance decreased from 7.5% to 4.4%. For a peak of 0.003, they decreased from 13.1% to 6.9%. If the level of the microphone changed, the gain moves to the new level in 0.2 to 1 second.
- `Converter(..., auto_level=False)` gives the engine without the automatic level.

- An echo filter for a far microphone (an option, off by default). The speech encoder learned from speech at a near microphone. The echo of a room makes it less accurate, although a speech recognizer has no problem with the same sound. The filter is the weighted prediction error method (WPE) in its recursive form. For each frequency band, it estimates the late echo from the sound 32 ms to 104 ms before, and subtracts it. It learns the room while you speak. It adds 24 ms of delay and uses 4% of one CPU core.

The echo filter was measured with `clear`, 18 utterances and 444 words. The room is a model of 4 m by 5 m with a decay time of 0.4 seconds. Each utterance was the start of a stream, so the filter did not know the room:

| Distance of the microphone | Word errors, no filter | Word errors, echo filter |
|---|---|---|
| 10 cm | 5.0% | 6.3% |
| 50 cm | 11.7% | 9.0% |
| 1 m | 22.1% | 16.0% |

- A speech recognizer made 2.3% to 4.1% errors on the microphone sound of these three rows.
- A filter that knows the room is better. In an offline test, a second pass over the same utterance gave 7.4% at 50 cm.
- The filter costs 6 words in 444 for a near microphone. That is the reason why it is an option.
- The quality estimate of NISQA did not change (4.79 and 4.77 at 50 cm).

The sharper output, the content shift, and the timbre slots at the learned length were selected with 4 voices. A test with 27 other voices and 16 other speakers used 324 conversions with `fast`. It compared the engine with and without these changes and the vector length of 1.45. The voice match is against a recording session that the profile did not get:

- The voice match increased from 0.694 to 0.714. The gain of 0.020 has a 95% interval of 0.017 to 0.023. Of the 27 voices, 24 gained, and the largest loss was 0.028.
- The vector length of 1.45 was selected with 12 of the 27 voices. The 15 voices that no selection used gave a gain of 0.022 for all the changes. The length of 1.45 gave 0.004 of this gain.
- For the 4 voices of the first selection, the same comparison gave +0.025.
- The word errors did not increase: 13.5% with the changes and 16.0% without, for the 8 voices that have this measurement. The speech before conversion gave 7.0% there, which shows that the speakers of this test are harder for the recognizer.

## The word test

This test counts wrong words against the true text of the speech. It uses 639 clips of 171 persons who are not in the training speech of these tests: LibriSpeech, VCTK, GLOBE V2 (many accents of English), EdAcc (conversations with strong accents), and single words. The six target voices are three men and three women. Two speech recognizers write what they hear (Parakeet TDT 0.6B v2 and Moonshine base), and the figure is their mean. The even clips select changes. The odd clips confirm a selected change, one time.

The speech encoder now keeps 3.2 seconds of the past. Before, it kept 0.32 seconds. The model did not change. On the odd clips, with 2278 words in sentences:

| Variant | Word errors, before | Word errors, now | Change, 95% interval | Voice match, before | Voice match, now |
|---|---|---|---|---|---|
| `fast` | 26.1% | 20.5% | -7.4 to -3.9 | 0.612 | 0.614 |
| `balanced` | 26.2% | 20.7% | -7.7 to -3.5 | 0.618 | 0.617 |
| `rich` | 23.0% | 19.4% | -5.2 to -1.9 | 0.623 | 0.610 |
| `clear` | 20.7% | 18.7% | -3.6 to -0.4 | 0.622 | 0.615 |

- Each of the six target voices has fewer word errors in each variant. Of the 124 speakers, 79 have fewer errors, 36 have more, and 9 have the same number.
- Most of the gain is for accents. For LibriSpeech and VCTK, no variant has a proven gain (each interval includes zero).
- Single words did not become better by a proven amount. Approximately half of them are wrong (47% to 52%).
- The voice match decreased by 0.013 for `rich` and by 0.007 for `clear`.
- The figures are higher than in the table of variants, because these speakers are more difficult and the reference is the true text.
- One block needs approximately 1 ms more compute time. The look-ahead did not change.
- The mean content frame of a voice is different with the longer memory (3 to 5, against 5.4 between two voices). Thus the engine keeps it under a new name in the profile. A profile without the new mean gets no content shift. To get the shift, add the recordings of the voice again.
- `tools/other_voices.npz` has no means for the longer memory. The other voices of `tools/train_voice.py` thus speak without a content shift. The effect on a new trained copy was not measured. Trained copies from before the change continue to work. Two of them had 21.2% and 22.2% word errors before, and 17.8% and 18.6% now (806 words). Their voice match decreased by 0.016 and 0.013.

## Measure

```
uv run pytest
uv run voice bench --variant fast
uv run bench/latency.py speech.wav fast
uv run --group eval bench/quality.py <LibriSpeech folder> <speaker models> <DNSMOS model> <output folder> fast:2:8:int8:sharpen=0,content_shift=0 fast:2:8:int8 fast:2:8:int8:learn=warm
```

`bench/quality.py` gives the figures in the table above. `bench/fetch_librispeech.py` downloads the speech that the measurement uses.

`<speaker models>` is one model file, or some model files with commas between them. The voice match is then the mean of the models. The figures in this file use three models that the engine does not use: WeSpeaker ResNet34, and CAM++ and ERes2Net of 3D-Speaker. Each configuration after the first also gets its difference to the first, with a 95% interval.

The option `learn=warm` gives the engine 60 seconds of other speech of each speaker before the conversion. This is the condition of `voice live` after its first minute. The option `learn=true` is the condition of `voice convert`. Without the option, each utterance is the start of a first session.

For the table of audio quantities, download all the speech of the target voices into a second folder with `python bench/fetch_librispeech.py <folder> all`. Then use the option `enroll`, for example `fast:2:8:int8:enroll=60` or `fast:2:8:int8:enroll=all`.

`bench/words.py` does the word test. Its speech and its recognizers are in `models/_experiments/word_test`:

```
uv run --with sherpa-onnx --with whisper-normalizer bench/words.py models/_experiments/word_test <model folder> <model folder> --part even
```

## Changes that gave no gain

Changes for fewer word errors, with the word test (even clips, `clear`, 2414 words, 6 target voices). The trainings used speech of up to 3,090 persons. The untrained models had 17.5% in this PyTorch test and 18.3% in the engine:

- Unlimited look-ahead for the speech encoder: 17.2%, against 17.5%. The delay does not cause the errors.
- Five trainings that listen to the output with a recognizer (wav2vec 2.0) and change the encoder, the decoder, or the two. Four of them had the word test, and each was worse: 21.0% to 25.5%, against 18.3%. In four of the five runs the comparison was 18 ms late. With the correct time, the loss did not decrease.
- Training of the encoder and the decoder together on real speech, with the loss function of MeanVC2 (2,293 persons, 11 hours): 16.1% after 22 minutes and 16.5% after 40 minutes, against 17.5%. The 95% intervals include zero (-3.1 to +0.3 and -2.7 to +0.8). The voice match decreased from 0.628 to 0.572 and 0.553. The encoder alone (18.2%) and the decoder alone (17.8%) gave no gain.
- The same training with content from speech that the engine converted to other voices (1,640 persons, 38 minutes): 18.9%, and a voice match of 0.608.
- Speech in the memory of the encoder before a single word: 46.5% to 47.9%, against 47.2%.

These changes were measured and are not in the engine:

- More decoder guidance toward the voice. The voice match decreased from 0.695 to 0.675, and stronger guidance broke the speech.
- A correction filter that moves the long-term spectrum of the output to that of the clip. The spectrum error decreased from 3 dB to 1 dB, but the voice match decreased by 0.003 to 0.007.
- A correction after the vocoder that moves the spectrum of each block to the mel frames of the decoder (`mel_match`). The mel error of the vocoder decreased from 2.8 dB to 1.7 dB. The voice match decreased from 0.708 to 0.698 for 4 voices.
- A blend at the joints between decoder blocks. The mel frames change by 5.4 dB at a joint and by 4.2 dB inside a block (`clear`). A blend of the first frames of a block with the look-ahead frames of the block before decreased the joint figure to 4.9 dB. The voice match (0.731 and 0.730), the quality estimate (4.82 and 4.80) and the word errors (4.4% and 5.1%) did not become better.
- More look-ahead for the vocoder. With 1 to 8 more frames, the mel error of the vocoder decreased from 4.24 dB to 4.17 dB and 4.09 dB. The voice match did not change.
- A voice vector that the engine adjusts until its own output matches the clip. The voice match decreased.
- A voice vector moved away from the mean of other speakers. The voice match did not change.
- The full-precision speaker encoder. The voice vector is the same (cosine 0.9998).
- An 8-bit vocoder. The sound quality decreased from 3.19 to 2.94.
- OpenVINO in the place of ONNX Runtime. Each model was slower on this CPU.
- The full-precision models in the place of the 8-bit models. The voice match and the word errors stayed in the spread (`--fp32` uses them).
- A vocoder fade of 5 ms or less in the place of 10 ms. The level change at the joints increased.
- A noise subtraction on the features that go to the speech encoder. With noise at 20 dB, the word errors did not decrease.
- A replacement of each content feature by the mean of its 4 nearest content features from the target's speech. Your voice in the output decreased (0.149 to 0.106), but the voice match decreased by 0.025.
- Five changes to the content shift. Each gave the same voice match or a lower voice match than the plain content shift:
  - A shift of 1.3 times the difference.
  - A different shift for each of 16 to 64 sound classes.
  - A mean of your voice from equal shares of the sound classes.
  - A speech detector that is off.
  - A shift that also makes the spread of each content feature equal to that of the target (0.693 and 0.693).
- Other shapes of the sharper output: 5 bins in the place of 3, the low bins only, the high bins only, and different quantities for the low and high bins. An amount of 1.0 or 1.5 gave less gain than 0.6.
- A map that moves the values of each mel bin to the distribution of real speech. The voice match decreased by 0.008 to 0.020. A level correction for each bin decreased it by 0.004 to 0.009.
- A sharper or a smoother decoder output along the time axis. The voice match changed by -0.005 and -0.001.
- A voice vector length of 1.15, 1.4, or 1.6 in the place of 1.45. For 8 voices, the voice match changed by -0.009, -0.002, and -0.001.
- A second pass over the settings with the vector length of 1.45, for 8 voices that no selection used. No change gave a gain outside the spread:
  - Timbre slots at 0.9 or 1.1 times the learned length (-0.001, -0.003).
  - A sharper output of 0.3 or 0.9 (-0.001, +0.001).
  - A content shift of 0.7 or 1.3 times the difference (-0.001, -0.001).
- A warm start for a file conversion: the engine first converts 4 seconds of the same file, and then starts the file. The voice match of the first 2.5 seconds did not change (-0.005, in the spread). The start of a stream is as good as its middle.
- The mean of the timbre slots of all the segments in the place of the timbre slots of the mean vector. The two are the same (cosine 0.9999).
- A noise filter on the microphone sound before the speech encoder (RNNoise and the FFT filter of FFmpeg, as an offline test). The word errors with noise did not decrease, and RNNoise increased them.
- A neural noise filter (GTCRN) on the microphone sound, mixed at 50% or 70% with the input. A test with 2 voices and 24 utterances used clean speech, noise at 20 dB and 10 dB, and room echo with noise. The mean word errors went from 14.1% to 13.4%, with a gain for one voice and a loss for the other. The quality estimate did not change. The filter adds 16 ms of delay. At full strength, it increased the word errors at 10 dB from 12.6% to 17.9%.
- Two other filters against room echo, as an offline test with `clear` and 444 words. A filter that decreases the late echo in each frequency band gave more word errors. The GTCRN noise filter also gave more. The test used a simple echo with a decay time of 0.5 seconds: 15.5% and 15.5% against 11.7% with no filter.
- A lower limit for the power in the echo filter that follows the level of each band. The word errors for a near microphone increased from 6.3% to 13.3%.
- A model that adds the frequencies from 8 kHz to 24 kHz to the output (NovaSR, 52 kB). On real 48 kHz speech, the level of its high band followed the real high band (correlation 0.90 from 8 kHz to 12 kHz). But the quality estimate at 48 kHz decreased from 4.50 to 4.32 for converted speech. For natural speech, it decreased from 4.42 to 4.29. Real 48 kHz speech got 4.43. The model also used 140 ms of CPU time for each second of audio.
- The enrollment equalizer on the recording that gives the mean content frame of the voice. For the messenger recording, the quality estimate was 4.64 against 4.61, and the word errors were 6.3% against 5.0%.
- An enrollment equalizer that corrects more than the full difference (an amount of 1.3). For the messenger recording, the quality estimate decreased from 4.62 to 4.54.
- An equalizer on the microphone sound, as an offline test with `clear`, 12 utterances and 272 words. The test used four microphone colors: that of a messenger recording, a dull microphone, a thin microphone, and a telephone band. Without the equalizer, the word errors were 7.7% to 8.1%, against 7.0% for the clean sound. NISQA was 4.76 to 4.85. The equalizer changed the word errors by 5 words or fewer in each case, in the two directions (5.9% to 9.2%).
- An input level that depends on the noise. A test with `clear` and 680 words used noise at 25 dB, 15 dB and 8 dB below the speech. The sample peaks were 0.3 to 0.003. With noise at 15 dB, a peak of 0.01 gave fewer word errors than a peak of 0.3 (9.7% and 12.1%). With noise at 25 dB, the level made no difference (8.1% and 8.2%). With noise at 8 dB, the low level was worse (23.8% and 21.6%). A peak of 0.003 was the worst in each condition (16.8% to 25.6%).
- The same noise filter on the clip of the voice before the speaker encoder. For a clip with noise at 15 dB, the voice match decreased from 0.647 to 0.634. For a clip with room echo, it did not change (0.669 and 0.662).

A search by hill climbing looked for better settings. Each result below comes from the second speaker model, on voices that the search did not use:

- Decoder settings (the length of the voice vector, the level of the start noise, the time of the middle step). The search selected a length of 1.45 and a noise level of 1.1. The voice match increased by 0.007 for the two voices of the search and by 0.000 for two other voices.
- A voice vector that moves in small steps while the speaker encoder of the engine is the judge. That judge gave a large gain (for example 0.68 to 0.81). The second speaker model gave +0.008, and two of the four voices became worse.
- The same search with two other speaker models and the speaker encoder of the engine as the judges together. On the speech of the search, the gain was 0.013 to 0.030 for each voice. On a recording session that the search did not get, the voice match decreased by 0.006.
- One voice vector for each pair of a speaker and a target voice, from the same search. The voice match changed by +0.003.
- A voice vector that gradient steps through the decoder adjust on the clip. The decoder error on other speech of the clip decreased by 30%. The voice match did not change, and the sound quality decreased from 3.33 to 3.20.
- The length of the segments for the voice profile. Segments of 8 to 13 seconds gave +0.004, which is in the spread of the measurement.
- A move of the input spectrum by 6% up or down on the frequency axis. The voice match did not change.
- A profile from recordings with a pitch shift that keeps the formants. A shift of 1.5 semitones moved the output pitch by 0.8 to 1.9 semitones. The voice match decreased from 0.70 to between 0.41 and 0.49.
- A pitch direction in the voice vector, from the pitch spread of the segments of each voice. For a voice that the fit did not use, the direction did not follow the pitch (correlation 0.1 to 0.3).
- A pitch correction after the vocoder. A pitch shifter decreased the voice match of real speech by 0.05 for each use. This is more than the correct pitch gives.

More decoder training on 441 speakers with many accents gave a small gain and a loss of sound quality. It is not in the engine. The speakers were from VCTK (accents of Britain, Ireland, the United States, and Canada), EdAcc (accents from all continents), VoxPopuli (English with the accents of 15 countries of Europe), and LibriSpeech, with 70 seconds for each speaker. The decoder trained for 3000 steps (75 minutes). The test used 21 other persons and 126 conversions:

- The voice match went from 0.667 to 0.669. The voices from VoxPopuli gained 0.04, and the voices from EdAcc lost 0.02.
- The word errors for speakers with a strong accent decreased from 45.6% to 42.7% (1365 words). For the other speakers, they stayed at 10.6%.
- The sound quality decreased from 4.56 to 4.34, because many of these recordings have a low quality (2.7).
- A trained copy that starts from this decoder has the same voice match as a trained copy from the standard decoder (0.715 and 0.717).

The file of this decoder is `models/_experiments/accent_decoder_clear_step3000.pt`. The engine does not use it.

Decoder training on many more speakers with clean recordings also did not make the voice of a new person closer. The speech was from 2842 speakers of GLOBE V2 (many accents of English, 9 to 30 seconds for each speaker), 89 of VCTK, and 89 of LibriSpeech. The test used 10 other persons and 60 conversions. The standard decoder gave a voice match of 0.625 and a match with the speaker of 0.148. It gave 23.4% word errors and a sound quality of 4.56.

- Training for 2000 steps with the loss function of MeanVC2 gave 0.606, 0.169, 23.7%, and 4.56.
- A second training changed the pitch and the timbre of the speech that gives the content. Thus the content has less of the voice of the speaker. After 2000 steps it gave 0.605, 0.154, 31.5%, and 4.43.
- A trained copy that starts from the first of these decoders had fewer word errors (23.3% against 27.8%) and more of the voice of the speaker (0.170 against 0.147). The voice match was the same (0.718 and 0.722).

For the training on one voice, two additions gave no gain. The test used 6 persons and 36 conversions, and training for 40 steps gave 0.722, 27.8%, and 4.21.

- Content from speech with a changed pitch and timbre gave 0.721, 28.9%, and 4.10.
- A second part of the loss function that keeps the output for other voices the same gave 0.697, 25.5%, and 4.33.
- Training for 300 steps gave the same result as 120 steps. With 60% of the change and 4 persons, it gave 0.712, 24.5%, and 4.52. The 120 steps gave 0.716, 24.5%, and 4.53.

Three other tests gave no gain:

- A noise filter (GTCRN) before the profile. With 8 voices, the voice match was 0.627 without the filter and 0.615 with it for clean recordings. With noise 33 dB below the speech, the figures were 0.627 and 0.620.
- A voice vector that gradient steps adjust until the mel frames of the decoder match one recording. The mel error on other speech of the recording decreased from 0.223 to 0.088. The voice match decreased from 0.36 to between 0.12 and 0.21.
- A text-to-speech model that clones a voice, to copy the accent also (MOSS-TTS-Nano, the ONNX release). On this CPU it made speech 1.9 to 2.8 times slower than real time, so it cannot be live.

With 5 minutes of the target voice, the decoder can learn from that speech. Three tests changed the voice inputs of the decoder (the voice vector and the 32 timbre slots that the decoder makes from it) with the loss function of MeanVC2. The decoder weights did not change. Each test decreased the decoder error on other speech of the target by 24% to 31%, and each test made the result worse.

The tests used two voices. The profile from the same audio gave them a voice match of 0.637, 8.8% word errors, and a sound quality of 3.29. The tests gave:

- The decoder learned from the speech of the target only: 0.600, 11.0%, 3.04.
- Four other voices spoke the words of the target, so that the content features did not come from the target's own voice: 0.588, 10.1%, 3.00.
- The same with a guidance of 3 in the loss function. The released decoder has a measured guidance of 2 in the condition that it learned in. With the longer voice vector of the engine, the figure is 3. Result: 0.569, 13.3%, 2.86.

A lower decoder error does not give a closer voice when only the voice inputs change. The pitch was the only gain: the pitch error decreased from 2.6 to 1.5 semitones. Training of the decoder weights on the voice does give a closer voice (refer to "A trained copy of a voice").

These methods did not give a closer voice than the trained copy or the profile. The judges are speaker models that the methods did not use:

- A speaker loss through the vocoder on all the decoder weights, with an ECAPA model. With weight 1, the voice match was 0.709 against 0.697, and the word errors were 31.3% against 24.4%. With weight 3, the figures were 0.646 and 36.8%.
- The same speaker loss on the voice vector only, for 20 to 80 steps: 0.642 to 0.649 against 0.658.
- A move of the voice vector along the pitch direction of 400 persons: 0.616 against 0.679.
- A profile that the engine corrects with the vector of its own output: 0.664 to 0.670 against 0.679.
- Training on recordings without the noise filter: 0.704 against 0.702. A noise filter with a limit of 12 dB gave 0.702.
- Less start noise for the decoder: 0.678 and 0.681 against 0.679.
- The noise filter on the speech of the speaker: 0.678 against 0.679.
- All of the weight change for the 15 persons of the second test: 0.745 against 0.754.
- 300 steps for the 4 persons with the lowest figures: 0.710 with 80% of the change and 0.690 with all of the change, against 0.700.
- A filter that gives each mel band of the output the mean and the spread of the recordings: 0.668 to 0.694 against 0.702.
- A different voice strength with the trained copy. An early test gave 0.691 (1.2), 0.703 (1.7), and 0.700 (2.0) against 0.702 (1.45). With the 15 persons and more speech, the results were 0.782 (1.7), 0.780 (2.0), and 0.759 (2.6) against 0.778. With the 6 new persons, 1.7 gave 0.750 and 2.0 gave 0.741, against 0.750.
- A strength for each voice, from a probe. The trained copy spoke the speech of six other persons with five strengths, and the speaker encoder of the engine measured the result. With the 15 persons, the best rule gave 0.785 against 0.778, and the lowest person increased from 0.712 to 0.727. With the 6 new persons, the same rule gave 0.736 against 0.750. The rule was a fit to the 15 persons.
- Other settings of the training, for the 6 new persons. The results were 0.755 (120 steps), 0.752 (300 steps), 0.740 (40% of the weight change), and 0.758 (80%) against 0.750. For the voice with no training, the results were 0.680 (strength 1.2) and 0.675 (1.7) against 0.682 (1.45).
- A different model that makes speech in the voice for the training (Seed-VC, 10 steps, a clip of 20 seconds). For two persons, its speech had a voice match of 0.677 and 0.574. The trained copy gave 0.70 and 0.73 with the same three speakers. On this CPU, Seed-VC was 8 times slower than real time.
- A guidance of 3 in the loss function with no other voices: 0.759 against 0.758 (15 persons). A guidance of 4 with the other voices: 0.705 against 0.710 (4 persons).
- All of the weight change with the other voices: 0.699 against 0.710 (4 persons).
- Five changes to the training with the other voices, for 5 persons. Each difference is smaller than the spread of 0.006:
  - 240 steps with 60 seconds of speech: 0.748 against 0.744. With 100 seconds of speech, more steps give a gain, and the tool uses them.
  - Twelve other voices: 0.743.
  - Recordings without the equalizer: 0.745.
  - The mean of the weights from step 60 to step 120: 0.747.
  - A learning rate that decreases to zero: 0.744.
- The trained decoder with full-precision weights in the place of 8-bit weights, for 5 persons. The voice match was the same (0.741 and 0.741). The word errors were 22.6% against 24.8%, which is in the spread of this test. The file is 54 MB in the place of 14 MB.
- More training for the 5 persons with the lowest figures, with 100 seconds of speech. The results were 0.747 (80% of the weight change), 0.748 (300 steps), and 0.742 (the two changes) against 0.752.
- 300 steps for all the 15 persons: 0.765 against 0.766. Other voices that speak 600 seconds of the recordings: 0.766.
- 300 seconds of speech for 5 persons: 0.744 to 0.760 against 0.755. One of these persons had 0.704 to 0.724 with 300 seconds, against 0.735 with 100 seconds.
- A second conversion of the result. The voice match increased by 0.007, and the word errors increased from 24% to 44%.
- The nearest mel frame of the recordings in the place of each output frame: 0.673 to 0.749 against 0.766.
- A training that gives more weight to one of the two sampler steps: 0.623 against 0.766. An L1 loss on the result of the two sampler steps: 0.733.
- Other engine settings with the trained copy, for 5 persons. An output that is not sharper gave 0.736, and a sharper output of 1.0 gave 0.741. No content shift gave 0.732. Timbre slots at 0.8, 1.3, and 1.6 times the learned length gave 0.740, 0.733, and 0.722. All these figures are against 0.744.
- A voice vector that moves away from the error of the result, for 5 persons. The speaker encoder of the engine measured the error on speech through the trained copy. The results were 0.712 and 0.594 against 0.744.
- A vocoder that learned from the recordings of the voice (300 steps, spectral loss), for 5 persons. The voice match was 0.751 against 0.744, and the quality estimate of NISQA decreased from 4.5 to 4.03.
- A vocoder that learned from 176 other persons with the same loss (1500 steps): 0.735 against 0.744.
- A vocoder that learned from the same 176 persons with discriminators (1200 steps). For 8 persons, real speech through the vocoder had 0.862 against 0.854. The conversions of 5 persons had 0.743 against 0.744, and the quality estimate of NISQA decreased from 4.5 to 4.0.

The vocoder is one cause of the remaining difference. An early check with clean studio recordings found no loss (0.911 and 0.909). A later check used the 15 persons. Real speech gave 0.876 against the reference, and the same speech through the vocoder gave 0.822. The loss is largest for low male voices in call recordings (0.94 to 0.81). Mel frames with the phases of the real speech gave 0.880, so the loss comes from the phases that the vocoder makes.

Speech of the person through the trained copy of that person gave 0.826, which is the figure of the vocoder. Speech of other persons through the trained copy gave 0.778. So the vocoder sets a limit of approximately 0.82 for the mean, and a different speaker loses 0.05 more. Three vocoders that learned from more speech gave no gain in conversions, and each had a lower sound quality (refer to the list above).

Two checks showed where the remaining difference does not come from:

- The pitch. A voice with a pitch error of 3.8 semitones had a voice match of 0.77.
- The timbre of the speaker in the content frames. Speech that went to a different voice and back gave 0.818, against 0.834 for the direct conversion.

Other ways to make one vector from many segments gave the same result as the mean:

- The mean of vectors with length 1.
- The median.
- A mean weighted by segment length.
- A mean without the farthest 10% to 50% of the segments.
- Segments of 3 to 5 seconds, or of 12 to 20 seconds.

## Limits

- The output is 16 kHz speech. It sounds like a telephone call with a wide band, not like a studio recording.
- The engine copies the tone of the voice. It keeps your accent, your rhythm, and your pitch movement. If the target person has an accent and you do not, the output does not have that accent.
- The engine keeps fewer words of a speaker with a strong accent. Two speakers with the accents of Bulgaria and Catalonia, from call recordings, gave 46% word errors after the conversion. Four speakers who read text with an accent of the United States gave 11%. The reference is what a speech recognizer hears in the speech before the conversion. More decoder training on speech with accents decreased the figure to 43% (refer to "Changes that gave no gain").
- The median pitch of the output is 1 to 2 semitones from the pitch of the target voice on average. The output pitch moves to the middle between low and high voices. No setting corrects it without a loss of voice match.
- A hiss on the microphone increases the word errors. With pink noise, `rich` gave 6.4% for clean speech, 10.9% at a signal-to-noise ratio of 20 dB, and 23.8% at 10 dB. Low noise of the fan type at 10 dB gave 9.0% against 7.7%.
- The echo of a room on the microphone increases the word errors more than noise does. A test with `clear` and 444 words used the model of a room of 4 m by 5 m. The echo of this room decays in 0.4 seconds. The word errors were 4.5% without the room and 5.0% with the microphone 10 cm from the mouth. They were 11.7% at 50 cm and 22.1% at 1 m. A room with a decay of 0.7 seconds gave 26.1% at 50 cm. A speech recognizer made 2.3% to 5.0% errors on the same microphone sound, so the words were clear before the conversion. The echo filter decreases this loss (refer to "How it works").
- A clip of the target voice with noise at 15 dB decreased the voice match by 0.006.
- The measurements are for English. The upstream models learned from Mandarin and English speech.
- A CPU that is slower than this one can need `--variant balanced` or `--wait`. Each of them gives the models more time for each second of audio.
- Other programs that use all the CPU cores cause few breaks. With 12 busy processes, `clear` had 2 breaks in 40 seconds, and the time for a block went from 19 ms to 31 ms.
- In clean speech, the word errors that remain are changes of one vowel in a word (for example "lake" to "leek"). They are at no special position in the sentence.
- No person did a listening test. The quality figures come from models.
- The speaker encoder has the CC BY-SA 3.0 license. If you give that file to other persons, you must obey that license.
