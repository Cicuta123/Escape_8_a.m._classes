# Escape the 8 AM Class

  A 2D runner for Windows and macOS controlled by a webcam. Steer with your index finger, jump with a V sign, make a fist to slide, and open your palm to pause. Reach the exit within 60 seconds. Running the full course takes 50 seconds, and each cat encounter uses three seconds of the same clock. The hallway and obstacles speed up continuously, reaching about 2.7 times the starting pace near the exit. Obstacles stay fixed on the scrolling floor after they spawn. Dodge the campus buildings by steering around them. The curved-roof building is labeled A1, A2, A4, or A5 at random. The library always appears as A3. Each of the eight cats appears once in a shuffled order on the full course. A cat collision automatically plays a three-second petting scene. The player crouches with the striped backpack on and rubs the cat's head. The cat gently nuzzles the hand. Play resumes if time remains. A collision or timeout raises the Absent attendance card from the bottom over 1.8 seconds. Reaching the exit raises the Signed-in card over the same duration. The teacher calls for Nai Wa, then the card crossfades to Absent.

## Start the game

### Windows

  To install on another Windows PC, copy the project folder, connect to the internet, and run **Install.cmd**. The script installs 64-bit Python 3.11 for the current user if needed, sets up the local environment, installs the packages in `requirements.txt`, and downloads the hand model if missing. Double-click **Play.cmd** to start the game.

### macOS

Use macOS 13 or later on Apple Silicon or Intel and install [64-bit Python 3.11](https://www.python.org/downloads/macos/). Open Apple's Terminal in the project folder and run:

```bash
bash Play.command
```

On the first run, the launcher creates a Mac virtual environment and installs the dependencies. Allow the camera prompt. If permission was denied earlier, enable Terminal or Python under **System Settings → Privacy & Security → Camera**, then relaunch. Use the Mac's built-in camera or a connected webcam.

The game uses the default camera, plays game audio, and gives each run a 60-second time limit. Close the window to quit.

## Controls

| Gesture | Action |
|---|---|
| Hold up your index finger | Start the countdown or steer left and right during the run |
| Hold up your index and middle fingers in a V | Jump over the pop quiz papers |
| Make a fist | Slide under the 8 AM attendance banner |
| Show an open palm briefly | Pause, resume, or restart from the result screen |

Keep your whole hand in view and face your palm toward the camera. You can switch straight between the V sign and a fist. A fist during a jump slides on landing, and a V sign during a slide jumps immediately. Point again to steer. The game pauses automatically after a brief loss of tracking and resumes when your hand is detected again.

## Project structure

| Path | Responsibility |
| --- | --- |
| `Play.cmd` and `Install.cmd` | Windows launch and installation. |
| `Play.command` | macOS installation and launch. |
| `main.py` | Open the window, read player input, and run the game loop. |
| `escape8am/hand_tracking.py` | Capture the latest camera frame and detect hand landmarks with MediaPipe Tasks. |
| `escape8am/gestures.py` | Convert landmarks to steering and gesture events. |
| `escape8am/game.py` | Update movement, obstacles, collisions, the timer, and the ending. |
| `escape8am/presentation.py` | Draw the corridor, obstacles, HUD, and ending screens. |
| `escape8am/attendance_art.py` | Scale and animate the Signed-in and Absent cards. |
| `escape8am/character.py` | Draw Na Wa and synchronize the 360-degree turn with the jump. |
| `escape8am/campus_cats.py` and `escape8am/cat_art.py` | Define the campus cats, load their sprites, and animate petting. |
| `escape8am/sound.py` | Play the sound effects and the English roll-call recording. |
| `escape8am/paths.py` | Locate project assets and the model independently of the working directory. |
| `assets/` | Character art, building art, cat sprites, attendance cards, and the roll-call recording. |
| `models/hand_landmarker.task` | [Google's pretrained Hand Landmarker model](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker), which runs locally. |

## How input reaches the screen

The camera supplies frames to MediaPipe, which returns hand landmarks. The gesture module interprets those landmarks and gives the game a steering target or an action. The game updates its state, then the renderer draws that state in the window.
