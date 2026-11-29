# Requirements Document

## Introduction

The commit pipeline turns one phone video of a place into one commit: a trained, cleaned
Gaussian splat `.ply`. It is step 1 of Revenant's build order. Registration of a second
commit, the diff, the API and the web app are out of scope.

The pipeline has five steps. Steps 1 and 2 run on the CPU on the owner's Mac. Step 3 runs on
a Modal GPU, and only when the owner has approved the spend. Steps 4 and 5 run on the Mac
after the trained splat is downloaded, sized for the owner's M1 with 8 GB of RAM.

1. **frames**: ffmpeg decodes the video; the sharpest frame of each time window is kept, up
   to a cap.
2. **cameras**: COLMAP places the frames; the solve check keeps the largest connected group
   of images; the result is undistorted into a scene folder.
3. **train**: gsplat trains a splat from the scene folder on Modal.
4. **clean**: floaters and near-transparent Gaussians are removed.
5. **check**: the result is confirmed to be a valid Gaussian splat and recorded as artifact
   kind `gaussian_ply` with a `report.json`.

All code is new. Settings and failure cases come from `docs/reconstruction-notes.md`, which
summarises earlier work on the same problem. Every default value below that comes from
those notes is labelled "reported by earlier work"; none of them has been measured in this
repo yet. Values with no source are labelled "proposed, unmeasured".

### Default values

Each value lives in a frozen settings dataclass with a comment naming its source.

| Setting | Default | Source |
|---|---|---|
| Longest accepted clip | 60 s | reported by earlier work |
| Frame cap | 150 | reported by earlier work ("default" preset; 120 fast, 200 quality) |
| Most windows per second of video | 4 | reported by earlier work |
| Scoring width | 320 px | reported by earlier work |
| Longest edge of saved frames | 1600 px | reported by earlier work |
| Fewest selected frames | 20 | reported by earlier work (fewest placed frames) |
| Sequential matching overlap | 15 | reported by earlier work (25 for quality) |
| Timeout per ffmpeg or COLMAP call | 1200 s | reported by earlier work |
| Solve check tie | 30 shared 3D points | reported by earlier work |
| Fewest kept images | 20 and at least 50 % of selected frames | user request (half) and earlier work (20) |
| Training length | 15,000 steps | reported by earlier work ("default" preset) |
| Training GPU | H100 | reported by earlier work: 15k steps on a room took 6.6 min on H100, 18.7 min on A10 |
| Training time budget | 3300 s, inside a 3600 s function timeout | proposed, unmeasured (earlier work used 3300 / 3550 s) |
| Opacity reset | every 3000 steps, clamp opacity to at most 0.01 | interval reported by earlier work; 0.01 clamp proposed, unmeasured |
| Cleanup opacity cut | 0.005 | reported by earlier work (0.05 visibly thinned a room) |
| Isolation rule | mean distance to 8 neighbours over 8x the median | reported by earlier work |
| Faint-splat guard | at least 8 splats in a cell losing over 10 % of its paint | reported by earlier work |
| Cleanup Cell edge | 2 × the median mean 8-neighbour distance | proposed, unmeasured |
| Largest removal share | 70 % | reported by earlier work |
| Fewest Gaussians in a result | 50,000 | proposed, unmeasured |
| Rotation zero-norm threshold | 1e-8 | proposed, unmeasured |
| Training Gaussian cap | 3,000,000 | proposed, unmeasured; sized so an 8 GB Mac can clean it (about 0.75 GB at SH degree 3). Earlier work capped at 4M on a 24 GB GPU |
| Chunk size for reads and neighbour queries | 262,144 Gaussians | proposed, unmeasured |
| Peak memory budget per Mac step (clean, check) | 1,500,000,000 bytes | proposed, unmeasured; earlier work reported its cleanup running on a 1.1M-Gaussian splat on a laptop CPU |

## Glossary

- **Owner**: the person who runs the CLI on their Mac and approves Modal spend.
- **CLI**: the command `uv run revenant commit <video> --name <commit> [--until cameras]`.
- **Commit_Name**: the id given with `--name`; matches `^[a-z0-9][a-z0-9_-]{0,63}$` and does not
  hold `__` (diff folders join two names with it; added 2026-11-23). It is an id, never a path.
- **Run_Folder**: `outputs/<Commit_Name>/`, holding `frames/`, `match/`, `colmap/`, `scene/`,
  `splat/`, `reports/` and `report.json`.
- **Pipeline**: the code under `pipeline/` that runs the five steps in order.
- **Stage**: one of `probe`, `frames`, `cameras`, `train`, `clean`, `check`. `probe` is the
  first part of the frames step.
- **Stage_Error**: an error raised by the Pipeline that carries a Stage name, a plain
  description of what went wrong, and capture advice the Owner can act on.
- **Prober**: the part of the frames step that reads duration, frame size, frame rate and
  rotation from the video with ffprobe.
- **Frame_Selector**: the part of the frames step that decodes the video through an ffmpeg
  pipe, scores frames and picks one per Window.
- **Decoded_Frame_Index**: the 0-based position of a frame in the decoded stream, counted by
  the Frame_Selector.
- **Window**: one of W contiguous, non-overlapping ranges of Decoded_Frame_Index that together
  cover the whole video, with `W = min(frame cap, floor(duration × 4))`; Window k covers
  indices `[floor(k·N/W), floor((k+1)·N/W))` where N is the number of decoded frames.
- **Blur_Score**: the variance of the Laplacian of a frame's grey copy scaled to the scoring
  width; higher is sharper.
- **Camera_Solver**: the part of the cameras step that runs COLMAP `feature_extractor`,
  `sequential_matcher`, `view_graph_calibrator`, `global_mapper` (with `mapper` as fallback).
- **COLMAP_Model**: one sparse reconstruction: `cameras.bin`, `images.bin`, `points3D.bin`.
- **Model_IO**: the reader and writer for COLMAP_Model binary files.
- **Placed_Image**: an image that a COLMAP_Model gives a camera pose.
- **Tie**: two Placed_Images observing at least the solve check tie (30) of the same 3D points.
- **Group**: a set of Placed_Images connected through Ties, directly or through other images.
- **Largest_Group**: the Group with the most images; ties are broken by the most observed 3D
  points, then by the lowest image id.
- **Solve_Check**: the part of the cameras step that keeps only the Largest_Group.
- **Scene_Folder**: `outputs/<Commit_Name>/scene/` with `sparse/0/` (pinhole cameras) and
  `images/` (undistorted colour frames).
- **Spend_Gate**: the local check that the environment variable `REVENANT_APPROVED_SPEND`
  equals `1`.
- **Modal_App**: the Modal app named `revenant-recon`, defined in `infra/modal/`.
- **Run_Volume**: the Modal volume named `revenant-recon-runs`, used only by the Modal_App.
- **Run_Id**: written "run id" in the criteria; the id the CLI creates for one training run
  of a Commit_Name (Requirement 10.6). It matches `^[a-z0-9][a-z0-9-]{0,63}$`, differs from
  every earlier Run_Id of the same Commit_Name, and is an id, never a path.
- **Trainer**: the gsplat 1.5.3 training function in the Modal_App.
- **Densification_End**: written "densification end" in the criteria; the training step at
  which densification stops, `min(15,000, floor(0.9 × training length))` (reported by earlier
  work). Opacity resets happen only at steps below it (Requirement 11.3).
- **Gaussian_Cap**: the training Gaussian cap.
- **Splat_PLY**: a binary little-endian PLY whose vertex element has float32 properties in
  this order: `x y z`, then optionally `nx ny nz`, then `f_dc_0..2`, then
  `f_rest_0..(3·((d+1)²−1)−1)` in channel-major order for an SH degree d of 0 to 3, then
  `opacity` (logit), `scale_0..2` (log), `rot_0..3` (w, x, y, z), then optionally extra
  properties.
- **PLY_IO**: the reader and writer for Splat_PLY files.
- **Cleaner**: the clean step.
- **Cell**: one cube of an axis-aligned grid anchored at the coordinate origin, with an edge
  of 2 times the median mean 8-neighbour distance of the finite Gaussians (proposed,
  unmeasured), used by the Cleaner's faint-splat guard (Requirement 13.4).
- **Paint**: for one Cell, the sum of the sigmoid opacities of the finite Gaussians whose
  centres lie in that Cell (Requirement 13.4).
- **Splat_Checker**: the check step.
- **Report**: `outputs/<Commit_Name>/report.json`, the summary of one commit run.
- **Step_Report**: `outputs/<Commit_Name>/reports/<step>.json`, one per step.
- **Fake_Tool**: a test stand-in for ffmpeg, ffprobe, COLMAP or Modal that is injected into
  the Pipeline in place of the real tool.

## Requirements

### Requirement 1: Command line

**User Story:** As the Owner, I want one command that turns a video into a commit, so that I can make a commit without running each tool by hand.

#### Acceptance Criteria

1. WHEN the Owner runs the CLI without `--until`, THE CLI SHALL run the frames, cameras, train, clean and check steps in that order. The frames and cameras steps SHALL run on the Mac. The train step SHALL run on the Modal_App only after the Spend_Gate check passes. The clean and check steps SHALL run on the Mac after the trained Splat_PLY is downloaded.
2. WHEN the Owner runs the CLI with `--until cameras`, THE CLI SHALL stop after the cameras step completes, make no call to Modal, print the Scene_Folder path, and exit with status 0.
3. IF the `--name` value does not match the Commit_Name pattern `^[a-z0-9][a-z0-9_-]{0,63}$`, or holds `__`, THEN THE CLI SHALL print the pattern and the rejected value to standard error, create or change no file under `outputs/`, and exit with status 2 before any step runs.
4. IF the video path does not exist, does not name a regular file, or names a file the Owner cannot open for reading, THEN THE CLI SHALL print the path it could not read to standard error, create or change no file under `outputs/`, and exit with status 2 before any step runs.
5. IF a step raises a Stage_Error, THEN THE CLI SHALL run no later step, print the Stage name, the description and the capture advice to standard error, and exit with status 1.
6. WHEN the check step passes, THE CLI SHALL print the path of the cleaned Splat_PLY and its Gaussian count as a whole number equal to the vertex count of that file, and exit with status 0.
7. THE CLI SHALL write files only inside the Run_Folder, and SHALL build every output path from the Commit_Name and fixed folder names only, never from any part of the video path or video file name.
8. IF the video argument or `--name` is missing, or `--until` has any value other than `cameras`, THEN THE CLI SHALL print the usage line to standard error, create or change no file under `outputs/`, and exit with status 2 before any step runs.
9. IF a step raises an error that is not a Stage_Error, THEN THE CLI SHALL run no later step, print the name of the running Stage and the error's description to standard error, and exit with status 1.

### Requirement 2: Run folder, reruns and atomic files

**User Story:** As the Owner, I want each commit's files in one predictable folder, so that I can find results and rerun a commit without losing or mixing work.

#### Acceptance Criteria

1. THE Pipeline SHALL write every file of a commit run, including temporary files, inside the Run_Folder, and SHALL create, change or delete no file outside the Run_Folder.
2. THE Pipeline SHALL write every file it writes itself (frames, matching copies, COLMAP_Model files written by Model_IO, Splat_PLY files, Step_Reports and the Report) by first writing a temporary file in the same folder under a name different from the final name, then renaming the temporary file over the final name. This does not apply to files that ffmpeg or COLMAP write directly.
3. IF the Pipeline stops while writing a file, THEN THE Pipeline SHALL leave the final name holding either its previous complete content or no file, and never a partly written file.
4. WHEN a commit run starts, THE Pipeline SHALL compute the SHA-256 of the given video file's bytes and record it in the Report before the frames step runs.
5. WHEN the Run_Folder already holds a completed cameras step for a video with the same SHA-256 as the given video, THE Pipeline SHALL reuse the existing Scene_Folder, skip the frames and cameras steps, leave the files of those two steps and their Step_Reports unchanged, and record both steps as reused in the Report. A completed cameras step means three things: a cameras Step_Report exists and records success, `scene/sparse/0/` holds `cameras.bin`, `images.bin` and `points3D.bin`, and `scene/images/` holds at least one image.
6. IF the Run_Folder holds a recorded SHA-256 equal to the given video's but no completed cameras step, THEN THE Pipeline SHALL rerun the frames and cameras steps and replace the files those steps wrote in the earlier run, so that no frame, matching copy, COLMAP_Model or Scene_Folder file from the earlier run remains.
7. IF the Run_Folder holds a Report or Step_Report recording a video SHA-256 that differs from the given video's, or holds any file but no recorded SHA-256, THEN THE CLI SHALL exit with status 2 before any step runs, leave every file in the Run_Folder unchanged, and print a message that names the Commit_Name and asks the Owner to choose a new one.
8. IF a step fails, whether by raising a Stage_Error or by any other error, THEN THE Pipeline SHALL leave the files and Step_Reports of the steps that finished unchanged, and SHALL NOT write a Step_Report recording success for the failed step.

### Requirement 3: Probe the video

**User Story:** As the Owner, I want unusable videos refused at once, so that I do not wait for a camera solve that cannot work.

#### Acceptance Criteria

1. WHEN the frames step starts, THE Prober SHALL read the video's duration in seconds, its frame size as width and height in pixels as stored, its frame rate in frames per second as reported by the container, and its rotation in degrees as one of 0, 90, 180 or 270 (0 when the video carries no rotation). It SHALL then record all four values in the frames Step_Report before the Frame_Selector decodes any frame.
2. IF the video contains zero video streams, THEN THE Prober SHALL raise a Stage_Error with Stage `probe` and advice to export the clip as an ordinary phone video (H.264 or HEVC).
3. IF the video's duration is strictly greater than the longest accepted clip (60 s, reported by earlier work), THEN THE Prober SHALL raise a Stage_Error with Stage `probe`. The error SHALL state the clip length in seconds and the limit, and SHALL advise trimming the clip or filming a shorter walk. A duration of exactly 60 s SHALL be accepted.
4. IF the video file does not exist or cannot be opened, or ffprobe exits with a non-zero status, or ffprobe runs past the per-call timeout (1200 s, reported by earlier work), THEN THE Prober SHALL raise a Stage_Error with Stage `probe`. The error SHALL say which of these happened and advise checking the file path or re-exporting the clip as an ordinary phone video.
5. IF the probed duration is missing, non-finite or not greater than 0 s, or the width or height is missing or not greater than 0 px, or the frame rate is missing or not greater than 0 frames per second, THEN THE Prober SHALL raise a Stage_Error with Stage `probe`. The error SHALL name the missing or invalid value and advise re-exporting the clip as an ordinary phone video.
6. IF the Prober raises a Stage_Error, THEN THE Pipeline SHALL stop before the Frame_Selector decodes any frame. No later Stage SHALL run, and no frame files SHALL be written to the Run_Folder's `frames/` folder.

### Requirement 4: Select frames

**User Story:** As the Owner, I want the sharpest frames spread across the whole video, so that the camera solve gets clear views of everything I filmed.

#### Acceptance Criteria

1. THE Frame_Selector SHALL decode frames by reading raw pixels from an ffmpeg pipe, SHALL give each frame received from the pipe the next Decoded_Frame_Index starting at 0, whatever the container's timestamps or frame rate say, and SHALL place each frame in a Window by its Decoded_Frame_Index, with N set to the number of frames received from the pipe.
2. THE Frame_Selector SHALL compute a Blur_Score for every decoded frame from a grey copy scaled to the scoring width (320 px) with its aspect ratio kept.
3. THE Frame_Selector SHALL select, from each Window that holds at least one decoded frame, the one frame with the highest Blur_Score, taking the lowest Decoded_Frame_Index when scores are equal, and SHALL select nothing from a Window that holds no decoded frame.
4. FOR ALL decoded videos and frame caps, THE Frame_Selector SHALL return at most the frame cap of frames (property).
5. FOR ALL decoded videos and frame caps, THE Frame_Selector SHALL return no two frames from the same Window (property).
6. THE Frame_Selector SHALL return the selected frames in strictly increasing Decoded_Frame_Index.
7. THE Frame_Selector SHALL save each selected frame to `frames/` under a name holding its Decoded_Frame_Index zero-padded to six digits, turned upright by the probed rotation (0°, 90°, 180° or 270°, so that width and height swap for 90° and 270°), with no colour change other than resampling, scaled down with its aspect ratio kept to within 1 px only when its longest edge exceeds the longest edge of saved frames (1600 px), and never enlarged.
8. THE Frame_Selector SHALL save a histogram-equalised grey copy of each selected frame in `match/`, under the same name and with the same width, height and orientation as the colour frame saved in `frames/`.
9. IF fewer frames than the fewest selected frames (20) are selected, THEN THE Frame_Selector SHALL raise a Stage_Error with Stage `frames` that states the selected count and the minimum of 20, with advice to film a longer, slower walk.
10. THE Frame_Selector SHALL record in the frames Step_Report the decoded frame count, the Window count, the selected frame count, every selected Decoded_Frame_Index with its Blur_Score, and the frame cap, scoring width and longest edge of saved frames that were used.
11. IF the ffmpeg pipe exits with a non-zero status, runs longer than the timeout per ffmpeg call (1200 s), or yields zero frames, THEN THE Frame_Selector SHALL raise a Stage_Error with Stage `frames` that names which of the three happened, with advice to re-export the video from the phone as a standard video file and try again, and SHALL leave no partly written file in `frames/` or `match/`.

### Requirement 5: Solve the cameras

**User Story:** As the Owner, I want COLMAP to place the selected frames on my Mac at no cost, so that I can test the camera solve before paying for training.

#### Acceptance Criteria

1. WHEN the cameras step starts, THE Camera_Solver SHALL run `feature_extractor` to extract SIFT features from every grey copy in `match/`, with GPU feature extraction turned off, one camera shared by all frames, and camera model OPENCV.
2. WHEN `feature_extractor` exits with code 0, THE Camera_Solver SHALL match features with `sequential_matcher` only, using the sequential matching overlap from the settings dataclass (default 15, reported by earlier work).
3. WHEN `sequential_matcher` exits with code 0, THE Camera_Solver SHALL run `view_graph_calibrator` and then, after `view_graph_calibrator` exits with code 0, `global_mapper`, both on the same COLMAP database.
4. IF `view_graph_calibrator` or `global_mapper` exits with a non-zero code without reaching the timeout, or `global_mapper` writes no COLMAP_Model with at least 1 Placed_Image, THEN THE Camera_Solver SHALL run the incremental `mapper` once on the same database and record in the cameras Step_Report the failed command, its exit code and the fact that `mapper` produced the result.
5. WHEN the mapper that ran last writes more than one COLMAP_Model, THE Camera_Solver SHALL keep the COLMAP_Model with the most Placed_Images, break ties by the most 3D points and then by the lowest model index, and record the Placed_Image count of every model in the cameras Step_Report.
6. IF any COLMAP call runs longer than the timeout per ffmpeg or COLMAP call (default 1200 s, reported by earlier work), THEN THE Camera_Solver SHALL terminate that call, use none of its output, run no further COLMAP command (including the `mapper` fallback), keep `frames/` and `match/` unchanged, and raise a Stage_Error with Stage `cameras` that names the COLMAP command and the timeout and advises filming a shorter clip.
7. IF neither `global_mapper` nor the `mapper` fallback writes a COLMAP_Model with at least 1 Placed_Image, THEN THE Camera_Solver SHALL raise a Stage_Error with Stage `cameras` and advice to film slowly with overlap between views, good light and textured surfaces in view.
8. THE Camera_Solver SHALL record in the cameras Step_Report the COLMAP version, plus each command it ran with that command's settings, exit code, seconds and resulting Placed_Image count. It SHALL write this report also when the step ends in a Stage_Error, listing the commands run up to and including the one that failed.
9. IF the `colmap` binary is not found or reports a version other than 4.2.1, THEN THE Camera_Solver SHALL raise a Stage_Error with Stage `cameras` that names the version found (or says none was found) and advises installing COLMAP 4.2.1, before it runs any COLMAP command.
10. IF `feature_extractor` or `sequential_matcher` exits with a non-zero code without reaching the timeout, THEN THE Camera_Solver SHALL run no further COLMAP command, keep `frames/` and `match/` unchanged, and raise a Stage_Error with Stage `cameras` that names the command and its exit code.
11. THE Camera_Solver SHALL complete the cameras step without the Spend_Gate set and without any call to the Modal_App or the Run_Volume.

### Requirement 6: Read and write COLMAP models

**User Story:** As a developer, I want a tested reader and writer for COLMAP's binary files, so that the solve check can edit a model without corrupting it.

#### Acceptance Criteria

1. WHEN given a COLMAP_Model folder, THE Model_IO SHALL read `cameras.bin`, `images.bin` and `points3D.bin` into arrays of cameras, images with their 2D points, and 3D points with their tracks. The arrays SHALL hold every value COLMAP stores in those files, keep the record order of each file, mark 2D points that have no 3D point as such, and be empty when a file declares zero records.
2. WHEN asked to write a COLMAP_Model to a folder, THE Model_IO SHALL write cameras, images and 3D points as `cameras.bin`, `images.bin` and `points3D.bin` in the binary format that COLMAP 4.2.1 reads.
3. FOR ALL valid COLMAP_Models, reading then writing then reading SHALL produce an equal model (round-trip property). The generated models SHALL cover 0 to 50 images and 0 to 500 3D points, the camera models PINHOLE, OPENCV and OPENCV_FISHEYE, and 2D points with and without a 3D point. "Equal" means the same ids in the same order, the same names, and every number bit-identical.
4. FOR ALL files written by the Model_IO, reading then writing again SHALL produce byte-identical `cameras.bin`, `images.bin` and `points3D.bin` (round-trip property).
5. IF a COLMAP binary file is missing, or its length in bytes differs from the length its declared counts require, THEN THE Model_IO SHALL raise an error that names the file. For a length mismatch, the error SHALL also state the expected and actual byte lengths. No partial model SHALL be returned.
6. IF `cameras.bin` holds a camera model id other than PINHOLE, OPENCV or OPENCV_FISHEYE, THEN THE Model_IO SHALL raise an error that names the file, the camera id and the model id.
7. IF a model given for writing has a 2D point that refers to a 3D point id not in the model, or a track entry that refers to an image id or 2D point index not in the model, or a 2D point and a track that disagree about their link, THEN THE Model_IO SHALL raise an error naming the first bad reference and SHALL leave every existing file in the target folder unchanged.

### Requirement 7: Solve check

**User Story:** As the Owner, I want loose stretches of the video removed before training, so that the splat has no floating second copy of what those stretches filmed.

#### Acceptance Criteria

1. WHEN the Camera_Solver has produced the COLMAP_Model used for the Scene_Folder, THE Solve_Check SHALL build Groups from Ties between its Placed_Images. Two Placed_Images share a 3D point when that point's track has observations from both images, and each shared point counts once however many observations it has. Every Placed_Image belongs to exactly one Group, and a Placed_Image with no Tie forms a Group of one.
2. FOR ALL COLMAP_Models, THE Solve_Check SHALL keep no image outside the Largest_Group (property).
3. FOR ALL COLMAP_Models, THE Solve_Check SHALL keep every image of the Largest_Group (property).
4. WHEN the Solve_Check drops an image, THE Solve_Check SHALL remove the image from `images.bin`, remove the image's observations from the tracks in `points3D.bin`, delete the 3D points left with no observation, and delete the image's file from `frames/` and `match/`.
5. FOR ALL COLMAP_Models, after the Solve_Check, Model_IO SHALL read the rewritten COLMAP_Model without error, every track in `points3D.bin` SHALL reference only kept images, every 2D point of a kept image SHALL reference an existing 3D point or none, and every 3D point that still has at least one observation from a kept image SHALL remain with those observations unchanged (invariant property).
6. FOR ALL COLMAP_Models whose Placed_Images all belong to one Group, THE Solve_Check SHALL leave the images, 3D points and observations of the COLMAP_Model unchanged and delete no file from `frames/` or `match/` (property).
7. IF the kept images number fewer than 50 % of the frames picked by the Frame_Selector, or fewer than 20 (including a COLMAP_Model with zero Placed_Images), THEN THE Solve_Check SHALL write the cameras Step_Report and then raise a Stage_Error with Stage `cameras`. The Stage_Error SHALL state how many frames were kept out of how many, and SHALL advise filming one slow, continuous path without quick turns, keeping part of the previous view in each new view. No train Stage SHALL start. A run that keeps exactly 50 % and at least 20 images passes.
8. WHEN the Solve_Check finishes, whether it passes or raises a Stage_Error, THE Solve_Check SHALL record in the cameras Step_Report the Group count, the Group sizes in descending order, the kept and dropped image counts, and the dropped image names in ascending order.

### Requirement 8: Scene folder

**User Story:** As the Owner, I want a standard pinhole scene folder, so that training reads the same input whatever the phone's lens.

#### Acceptance Criteria

1. WHEN the Solve_Check passes, THE Camera_Solver SHALL undistort every colour frame in `frames/` whose image belongs to the Largest_Group, write the undistorted frames to `scene/images/`, and write a COLMAP_Model to `scene/sparse/0/` in which every camera uses the COLMAP `PINHOLE` or `SIMPLE_PINHOLE` model, so that no camera has distortion parameters.
2. THE Camera_Solver SHALL write the Scene_Folder so that three sets of image names are identical, with no image added or missing: the files in `scene/images/`, the Placed_Images in `scene/sparse/0/`, and the images kept by the Solve_Check.
3. WHEN the Scene_Folder files are written and they satisfy criteria 1, 2 and 4, THE Camera_Solver SHALL write the cameras Step_Report marking the cameras step as completed, recording the video's SHA-256, the number of images in the Scene_Folder and the number of 3D points in `scene/sparse/0/`.
4. THE Camera_Solver SHALL give each image in the Scene_Folder the same rotation and translation, within an absolute difference of 1e-6 per component, as that image has in the COLMAP_Model accepted by the Solve_Check, and SHALL make each image file's pixel width and height equal the width and height of its camera in `scene/sparse/0/`.
5. IF undistortion exits with an error, runs past the 1200 s per-call timeout, or produces a Scene_Folder that fails criterion 1, 2 or 4, THEN THE Camera_Solver SHALL raise a Stage_Error with Stage `cameras` and SHALL NOT mark the cameras step as completed, so that no later run reuses that Scene_Folder.
6. WHEN the solved cameras agree on an estimated up axis and the highest sampled image ray reaches less than 40 degrees above the inferred horizon, THE pipeline SHALL include capture advice in the cameras report, commit report and successful CLI output. Limited upward coverage SHALL allow the commit to finish.

### Requirement 9: Spend gate and "ready to train"

**User Story:** As the Owner, I want nothing on Modal to start or build unless I approved the spend for that run, so that no money is spent by accident.

#### Acceptance Criteria

1. WHEN the cameras step completes, or is recorded as reused in the Report, and the CLI was run without `--until cameras`, THE CLI SHALL check the Spend_Gate on the Mac once, before any Modal call, image build, Run_Volume access or upload.
2. THE Spend_Gate check SHALL pass only when `REVENANT_APPROVED_SPEND` is set to exactly the one-character string `1`. It SHALL fail when the variable is unset, empty, or has any other value, including `0`, `true`, `yes` and `1` with surrounding whitespace.
3. IF the Spend_Gate check fails, THEN THE CLI SHALL make zero Modal calls, image builds, Run_Volume accesses and uploads, as recorded by the Modal Fake_Tool in tests. It SHALL print "ready to train" with the absolute Scene_Folder path and the command to continue (`REVENANT_APPROVED_SPEND=1 uv run revenant commit <video> --name <commit>`), with `<video>` and `<commit>` replaced by the values the Owner gave. It SHALL then set the Report status to `ready_to_train` and exit with status 3.
4. IF the Spend_Gate check fails, THEN THE CLI SHALL leave the Scene_Folder and the existing Step_Reports for the frames and cameras steps byte-for-byte unchanged, and SHALL write no Step_Report for the train, clean or check steps.
5. THE Pipeline SHALL leave `REVENANT_APPROVED_SPEND` unchanged in its own process environment for the whole run: an unset variable stays unset, and a set variable keeps its exact value.
6. WHEN the Modal_App module is imported or run, whether through the CLI or directly with Modal's own command line, THE Modal_App SHALL check the Spend_Gate at the top of the module, before it defines any image, volume or function.
7. IF the Modal_App module's Spend_Gate check fails, THEN THE Modal_App SHALL raise an error that names `REVENANT_APPROVED_SPEND` and says it must be set to `1`, and SHALL define no image, volume or function.

### Requirement 10: Modal app, volume and pinned versions

**User Story:** As the Owner, I want the GPU environment fully pinned, so that a training run today and next week use the same software.

#### Acceptance Criteria

1. THE Modal_App SHALL be named `revenant-recon` and SHALL read and write run files only in the Run_Volume under `runs/<Commit_Name>/<run id>/`, building that path from the Commit_Name, the run id and fixed folder names only.
2. THE Modal_App SHALL pin every apt package as `name=version`, every pip package as `name==version` with no version ranges, every git source by full commit SHA, and the base image `nvidia/cuda:12.4.1-devel` (its full tag, including the OS suffix) by tag plus `sha256` digest, with torch 2.6.0 built for CUDA 12.4 and gsplat 1.5.3 built from its PyPI sdist checked against a pinned SHA-256.
3. THE Modal_App SHALL compile gsplat's CUDA kernels during the image build for exactly the CUDA architectures 8.0, 8.6, 8.9 and 9.0, and SHALL fail the image build when the compiled kernels cannot be imported, so that no Trainer call compiles CUDA code.
4. THE Modal_App SHALL import Splat_PLY writing and scene reading from `pipeline/` and SHALL hold no copy of those functions under `infra/modal/`. Cleaning and checking SHALL NOT run on the Modal_App.
5. THE Modal_App SHALL read Modal credentials only from the environment or Modal's own configuration, and SHALL write no credential value to any source file, any file in the Run_Folder or Run_Volume, any log line or any report.
6. WHEN the CLI starts a training run after the Spend_Gate check passes, THE CLI SHALL create a run id that matches `^[a-z0-9][a-z0-9-]{0,63}$` and differs from every earlier run id of the same Commit_Name, and SHALL record the run id in the Report.
7. IF the downloaded gsplat sdist's SHA-256 differs from the pinned SHA-256, THEN THE Modal_App's image build SHALL fail before compiling gsplat and SHALL install no gsplat.
8. THE Modal_App SHALL declare every pinned version, digest and SHA-256 in a form that a CPU test can read and check against criteria 2 and 3 without importing Modal, building an image or passing the Spend_Gate.

### Requirement 11: Train the splat

**User Story:** As the Owner, I want a splat trained from my scene folder on a GPU, so that I get a viewable 3D result of the place.

#### Acceptance Criteria

1. WHEN the Spend_Gate check passes, THE CLI SHALL upload the Scene_Folder's `sparse/0/` and `images/` to the Run_Volume and call the Trainer once with the run's settings: training length, training time budget, SH degree 3, loss weights, densification end and opacity reset interval.
2. THE Trainer SHALL create one Gaussian per 3D point in the Scene_Folder's `sparse/0/`, at that point's position and colour, and train on the training GPU for the training length (15,000 steps by default) with the loss 0.8 × L1 + 0.2 × (1 − SSIM).
3. WHEN training reaches a step s where s > 0, s is a multiple of 3000, and s is less than the densification end (min(15,000, floor(0.9 × training length)), reported by earlier work), THE Trainer SHALL itself clamp every Gaussian's opacity to at most 0.01 (twice the 0.005 prune opacity, which is gsplat's own reset value; proposed, unmeasured), without relying on gsplat's DefaultStrategy reset. For the default 15,000 steps the reset steps are 3000, 6000, 9000 and 12000.
4. WHEN the training time, counted from the start of the first training step, reaches the training time budget (3300 s) before the training length is reached, THE Trainer SHALL stop after the current step, write the splat as in criterion 5, and record the reached step count and a stop reason of "time budget" in the train Step_Report.
5. WHEN training stops, THE Trainer SHALL write the trained splat as a Splat_PLY with SH degree 3 (45 `f_rest` properties), with every rotation normalised so that |‖(rot_0..rot_3)‖ − 1| ≤ 1e-5, and holding only the Gaussians whose properties are all finite.
6. WHEN the Trainer returns, THE CLI SHALL download the trained Splat_PLY to `splat/trained.ply` in the Run_Folder and compare its SHA-256 with the SHA-256 the Trainer reported.
7. WHEN training stops, THE Trainer SHALL record these values in the train Step_Report: the gsplat, torch and CUDA versions; the GPU name; the training length; the reached step count; the stop reason ("training length" or "time budget"); the densification end; the list of steps at which it applied the opacity reset; the Gaussian count written; the count of non-finite Gaussians dropped; and the seconds from the start of the first step until the Splat_PLY is written.
8. IF the Trainer raises an error or the Modal call runs past the 3600 s function timeout, THEN THE CLI SHALL raise a Stage_Error with Stage `train` that includes the Modal run id, leave the Scene_Folder unchanged, and leave no file at `splat/trained.ply`.
9. IF the downloaded file's SHA-256 differs from the one the Trainer reported, THEN THE CLI SHALL delete the downloaded file, leave the Scene_Folder unchanged, and raise a Stage_Error with Stage `train` saying that the download did not match and that the same command can be run again.
10. IF no Gaussian with all-finite properties remains when training stops, THEN THE Trainer SHALL write no Splat_PLY and raise an error that the CLI reports as in criterion 8.
11. THE Trainer SHALL stop densification from adding Gaussians once the count reaches the Gaussian_Cap, so that the written Splat_PLY holds at most the Gaussian_Cap Gaussians, and SHALL record in the train Step_Report the step at which the cap was reached, or null.
12. WHEN a commit requests depth or walls, THE pipeline SHALL estimate per-frame depth on Modal and align it to points observed by that frame. IF a frame has insufficient or inconsistent observations, THE Trainer SHALL use its RGB without a depth target.
13. WHEN walls are requested and fitted depth is available, THE pipeline SHALL test planar depth updates against separate views from the same capture and apply only updates supported by both the fitting and verification views. The update SHALL preserve the pixels with valid geometry.
14. WHEN fitted geometry is available, THE Trainer SHALL bound additional seeds by the Gaussian cap and report the geometry requested, geometry used and supervised step count. A commit SHALL fall back to fitted depth or SfM when a requested prior is unavailable.
15. WHEN comparing captures, THE newer aligned model SHALL use the older commit's applied geometry mode. IF the placement cannot apply that mode, THE comparison SHALL preserve both commits and report why it withheld the diff.

### Requirement 12: Read and write Splat_PLY files

**User Story:** As a developer, I want a tested Splat_PLY reader and writer, so that every viewer can open the files and no field is lost between steps.

The PLY_IO is a faithful serialiser: it writes and reads non-finite values (NaN and infinities) unchanged (criterion 3). Dropping non-finite Gaussians is the job of the Trainer (Requirement 11.5) and the Cleaner (Requirement 13.1), not of the PLY_IO.

#### Acceptance Criteria

1. WHEN given N Gaussians with an SH degree d from 0 to 3, THE PLY_IO SHALL write a Splat_PLY whose header declares a vertex element of count N and whose float32 properties appear in this order: `x y z`, then `nx ny nz` only when normals are supplied, then `f_dc_0..2`, then `f_rest_0..(3·((d+1)²−1)−1)` in channel-major order (the first (d+1)²−1 values are red, the next (d+1)²−1 are green, the last (d+1)²−1 are blue), then `opacity`, `scale_0..2`, `rot_0..3`, then any extra properties in the order they were supplied.
2. WHEN given a Splat_PLY, THE PLY_IO SHALL return the SH degree, plus one row per vertex for positions, normals (or an indication that the file has none), SH colours, opacities, scales, rotations and each extra property under its name in file order, with every value equal to the float32 stored in the file and no conversion applied (opacity stays a logit, scales stay logs, rotations stay unnormalised (w, x, y, z)).
3. FOR ALL Gaussian sets with an SH degree from 0 to 3, any count from 0 upward, with or without normals, with zero or more extra float32 properties, and with any float32 values including NaN and infinities, writing then reading SHALL return every field bit-for-bit equal, in the same order (round-trip property).
4. IF a file does not start with a PLY header, declares a format other than binary little-endian, or has no vertex element, THEN THE PLY_IO SHALL raise an error that names the file path and which of these problems was found, and SHALL return no arrays.
5. IF a file's vertex element lacks a property the Splat_PLY definition requires, stores any vertex property as a type other than float32, has the required properties out of the order in criterion 1, or has a number of `f_rest_*` properties other than 0, 9, 24 or 45, THEN THE PLY_IO SHALL raise an error that names the file path and the first property found at fault.
6. IF a file's body holds fewer bytes than the vertex count times the bytes per vertex row declared in the header, THEN THE PLY_IO SHALL raise an error that names the file path and gives the expected and actual byte counts.
7. IF the arrays given to the writer have different row counts, an SH degree outside 0 to 3, an extra property name that is empty or repeats a standard Splat_PLY property name, or the write fails partway, THEN THE PLY_IO SHALL raise an error naming the problem, leave no new or partial file at the target path, and leave any file already at that path byte-for-byte unchanged.

### Requirement 13: Clean the splat

**User Story:** As the Owner, I want floaters and invisible Gaussians removed, so that the commit looks like the place and not like noise around it.

#### Acceptance Criteria

1. THE Cleaner SHALL remove every Gaussian that has a NaN or infinite value in any vertex property of `splat/trained.ply`, including normals and extra properties after `rot_3`.
2. THE Cleaner SHALL remove every finite Gaussian whose opacity after the sigmoid is strictly below the cleanup opacity cut (0.005), unless the faint-splat guard in criterion 4 keeps it. A Gaussian at exactly 0.005 is kept.
3. THE Cleaner SHALL remove every finite Gaussian whose mean Euclidean distance from its centre (`x y z`) to the centres of its 8 nearest other finite Gaussians is strictly greater than 8 times the median of that mean distance over all finite Gaussians.
4. THE Cleaner SHALL keep every Gaussian that criterion 2 would remove when its centre lies in a Cell that holds at least 8 finite Gaussian centres and where the Gaussians below the opacity cut hold strictly more than 10 % of the Cell's Paint. A Cell is a cube of an axis-aligned grid anchored at the coordinate origin, with an edge of 2 times the median mean 8-neighbour distance from criterion 3 (proposed, unmeasured); a Cell's Paint is the sum of the sigmoid opacities of the finite Gaussians whose centres lie in it. The guard applies only to criterion 2; criteria 1 and 3 still remove guarded Gaussians.
5. THE Cleaner SHALL remove Gaussians only under criteria 1 to 3 and 18, and SHALL NOT remove any Gaussian because of its distance from the scene centre, the origin or the cameras.
6. IF the removed Gaussians make up strictly more than the largest removal share (70 %) of the Gaussians in `splat/trained.ply`, THEN THE Cleaner SHALL raise a Stage_Error with Stage `clean` that states the share that would have been removed and the 70 % limit and advises filming again with steadier motion, SHALL NOT write `splat/clean.ply`, and SHALL leave `splat/trained.ply` unchanged.
7. WHEN the cleanup rules pass, THE Cleaner SHALL write the kept Gaussians to `splat/clean.ply` as a Splat_PLY with the same vertex properties in the same order as `splat/trained.ply`, bit-identical property values and the Gaussians in their original relative order, replacing any earlier `splat/clean.ply` only once the new file is complete.
8. WHEN the Cleaner finishes, THE Cleaner SHALL record in the clean Step_Report the input Gaussian count, the count removed by each rule, the count kept by the faint-splat guard, the kept count, the removed share, and the opacity cut, isolation factor, neighbour count, guard settings, Cell edge and minimum camera count. Each removed Gaussian SHALL be counted once under the first rule that removes it, and the input count SHALL equal the kept count plus the removal counts.
9. IF `splat/trained.ply` is missing or cannot be read as a Splat_PLY, THEN THE Cleaner SHALL raise a Stage_Error with Stage `clean` that names the problem and advises re-running the train step, and SHALL NOT write `splat/clean.ply`.
10. IF fewer than 9 finite Gaussians remain after criterion 1, THEN THE Cleaner SHALL raise a Stage_Error with Stage `clean` that states the finite count and advises filming again with more of the place in view, and SHALL NOT write `splat/clean.ply`.
11. WHEN the CLI has downloaded `splat/trained.ply` and its SHA-256 matches the one the Trainer reported (Requirement 11.6), THE CLI SHALL run the Cleaner in its own child process on the Owner's Mac. During the clean step it SHALL make zero Modal calls and zero Run_Volume accesses, as recorded by the Modal Fake_Tool in tests.
12. WHEN the Cleaner reads `splat/trained.ply`, THE Cleaner SHALL read the vertex rows in chunks of at most the chunk size, never loading the whole file at once. It SHALL keep in memory, for the whole splat, only positions, opacities and per-Gaussian flags. It SHALL leave `splat/trained.ply` byte-for-byte unchanged whether the clean step succeeds or raises a Stage_Error.
13. WHEN the Cleaner runs the 8-nearest-neighbour queries of criteria 3 and 4, THE Cleaner SHALL pass at most the chunk size of centres to each query call on the KD-tree, as recorded by an injected KD-tree in tests.
14. WHEN the Cleaner writes `splat/clean.ply`, THE Cleaner SHALL copy the kept rows from `splat/trained.ply` in chunks of at most the chunk size, never building all kept rows in memory at once.
15. FOR ALL Splat_PLY inputs and every chunk size from 1 to 262,144, THE Cleaner SHALL write a `splat/clean.ply` byte-identical to the one it writes with a single chunk holding every Gaussian, and SHALL record the same counts in the clean Step_Report (property).
16. WHEN the Cleaner, using the real scipy KD-tree, cleans a `splat/trained.ply` that holds at most the Gaussian_Cap Gaussians with SH degree 3 and at most 62 float32 properties per vertex, THE Cleaner SHALL keep the peak resident memory of its child process at or below the peak memory budget. It SHALL record that peak in bytes, and the budget, in the clean Step_Report.
17. IF the vertex count declared in the header of `splat/trained.ply` is greater than the Gaussian_Cap, THEN THE Cleaner SHALL raise a Stage_Error with Stage `clean` before reading any vertex data. The error SHALL state the count and the cap and advise re-running the train step. A header declaring Gaussian_Cap + 1 vertices with an empty body SHALL get this error, not the short-body error of criterion 9. The Cleaner SHALL NOT write `splat/clean.ply`, and SHALL leave `splat/trained.ply` unchanged. A file with exactly the Gaussian_Cap Gaussians is accepted.
18. AFTER criteria 1 to 3, THE pipeline's Cleaner SHALL remove remaining Gaussians whose centres project at positive depth inside the image bounds of fewer than two training cameras. Each camera uses its own undistorted PINHOLE intrinsics and world-to-camera pose. The rule applies to both standalone commits and the training scene produced by joint registration. IF the model cannot be read or has fewer than two valid cameras, THE Cleaner SHALL fail with advice before writing the result.

### Requirement 14: Check the result

**User Story:** As the Owner, I want the result confirmed as a real trained Gaussian splat, so that a sparse point cloud or a broken file is never passed off as a commit.

#### Acceptance Criteria

1. WHEN the check Stage runs, THE Splat_Checker SHALL accept `splat/clean.ply` only if the file reads as a Splat_PLY, every required property is present as float32 for every Gaussian, and the file passes criteria 3, 4, 5, 8 and 9. The required properties are `x y z`, `f_dc_0..2`, `f_rest_0..(3·((d+1)²−1)−1)` for the file's SH degree d of 0 to 3, `opacity`, `scale_0..2` and `rot_0..3`.
2. FOR ALL Splat_PLY files of SH degree 0 to 3, with any Gaussian count of at least 1, with or without `nx ny nz` and with or without extra properties after `rot_3`, from which exactly one required property is removed, THE Splat_Checker SHALL reject the file and name exactly the removed property as missing, whatever other reasons for rejection it also reports (property).
3. IF any Gaussian in the result has a NaN or infinite value in any required property, or a rotation `rot_0..3` whose Euclidean norm is below 1e-8 (proposed, unmeasured), THEN THE Splat_Checker SHALL reject the result and state how many Gaussians failed and the 0-based index of the first one.
4. IF the result's Gaussian count, read from the file, is below the fewest Gaussians in a result (50,000), THEN THE Splat_Checker SHALL reject the result and state the count and the minimum.
5. IF every result position, compared after the 3D point positions are rounded to float32, lies within 1e-6 × max(1, |coordinate|) on each axis of some 3D point of the Scene_Folder's `sparse/0` COLMAP_Model, THEN THE Splat_Checker SHALL reject the result as an untrained point cloud, whether or not the result's Gaussian count equals the 3D point count.
6. IF the Splat_Checker rejects the result, THEN THE Splat_Checker SHALL raise a Stage_Error with Stage `check` listing every reason for rejection, leave `splat/clean.ply` byte-for-byte unchanged for inspection, and write no `gaussian_ply` artifact into the Report.
7. WHEN the Splat_Checker accepts the result, THE Splat_Checker SHALL record the result in the Report as artifact kind `gaussian_ply` with its path relative to the Run_Folder, its SHA-256 and byte size (both computed from the same bytes that were checked), its Gaussian count and its SH degree.
8. IF `splat/clean.ply` is missing, is 0 bytes, is not binary little-endian, or holds a different amount of vertex data than its header declares, THEN THE Splat_Checker SHALL reject the result and state which of these four failures occurred.
9. IF Model_IO cannot read the Scene_Folder's `sparse/0` COLMAP_Model, THEN THE Splat_Checker SHALL reject the result and state that the untrained-point-cloud check could not run, rather than skip that check.
10. WHEN the clean step has written `splat/clean.ply`, THE CLI SHALL run the Splat_Checker in its own child process on the Owner's Mac, with zero Modal calls and zero Run_Volume accesses.
11. THE Splat_Checker SHALL read `splat/clean.ply` in chunks of at most the chunk size. It SHALL query the result positions against a KD-tree of the Scene_Folder's 3D points in chunks of at most the chunk size. It SHALL keep its child process's peak resident memory at or below the peak memory budget for a file of up to the Gaussian_Cap Gaussians, and record that peak in bytes in the check Step_Report.

### Requirement 15: Reports

**User Story:** As the Owner, I want a report for every run, so that I can see what each run did and tell real runs from test runs.

#### Acceptance Criteria

1. WHEN a step finishes or raises a Stage_Error, THE Pipeline SHALL write that step's Step_Report as a valid JSON object holding the step's inputs, settings, counts, wall-clock seconds as a non-negative number, the version string of every ffmpeg, COLMAP, gsplat or torch tool the step called, and `simulated`.
2. WHEN a run ends, THE Pipeline SHALL write the Report as a valid JSON object holding the Commit_Name, the video's file name without its folder, the video's SHA-256 as 64 lowercase hex characters, the probed duration in seconds, the decoded frame count, the selected frame count, the Placed_Image count, the kept image count, the trained Gaussian count, the cleaned Gaussian count, the wall-clock seconds of each step that ran, the status, `simulated`, and the artifact record.
3. IF a step did not run in a run because the run stopped earlier, THEN THE Pipeline SHALL record that step's counts, seconds and artifact record in the Report as null, never as 0, and SHALL mark a step that Requirement 2 reused as reused, with no seconds counted for it.
4. THE Pipeline SHALL set the Report status to exactly one value: `completed` when all five steps finish and the Splat_Checker accepts the result, `cameras_done` when the run stops after the cameras step because of `--until cameras`, `ready_to_train` when the Spend_Gate check fails, and `failed` when a step raises a Stage_Error. For `failed`, THE Pipeline SHALL also record the Stage and the description.
5. IF a Fake_Tool took part in the run, or a Step_Report reused from an earlier run has `simulated` set to `true`, THEN THE Pipeline SHALL set `simulated` to `true` in the Report and in every Step_Report written by the run.
6. IF no Fake_Tool took part in the run and every reused Step_Report has `simulated` set to `false`, THEN THE Pipeline SHALL set `simulated` to `false` in the Report and in every Step_Report written by the run.
7. WHEN a run ends with status `completed`, `cameras_done`, `ready_to_train` or `failed`, THE Pipeline SHALL write the Report before the CLI exits.
8. THE Pipeline SHALL write into the Report and Step_Reports no environment variable value, token or credential; a test sets a known secret value in the environment and checks that it appears in the bytes of no report.
9. IF a step raises an error that is not a Stage_Error, THEN THE Pipeline SHALL write the Report with status `failed`, the name of the Stage that was running, and a description naming the error type, and SHALL then let the CLI exit with a non-zero status.
10. IF the CLI exits with status 2 before any step runs, THEN THE Pipeline SHALL write no Report and leave any existing Report in the Run_Folder byte-for-byte unchanged.

### Requirement 16: Tests

**User Story:** As a developer, I want the pipeline tested on the CPU without network or Modal, so that `scripts/check.sh` can run before every commit at no cost.

#### Acceptance Criteria

1. THE Pipeline SHALL accept ffmpeg, ffprobe, COLMAP and every Modal call (upload, training, download) as injected tools, so that tests can replace each of them with a Fake_Tool.
2. THE test suite SHALL pass on the CPU with the network unavailable and `REVENANT_APPROVED_SPEND` unset, and SHALL make no Modal call, image build or Run_Volume access.
3. THE test suite SHALL check with Hypothesis, using at least 100 generated examples per property, the frame cap and one-frame-per-Window properties (Requirement 4.4, 4.5), the Solve_Check properties (Requirement 7.2, 7.3, 7.5), the Model_IO round trip (Requirement 6.3), the PLY_IO round trip (Requirement 12.3) and the Splat_Checker missing-property rejection (Requirement 14.2).
4. IF the real `ffmpeg` or `colmap` binary is not found on the PATH, THEN THE test suite SHALL skip only the tests marked as needing that binary, report each skip with the name of the missing binary, and run all other tests.
5. WHERE the environment variable `REVENANT_DESK_VIDEO` holds the path of an existing regular file, THE test suite SHALL run the CLI with `--until cameras` on that file on the Mac and pass only when the CLI exits with status 0, the Report status is `cameras_done`, the Report has `simulated` set to `false`, and the Scene_Folder holds at least 20 kept images.
6. THE pipeline modules SHALL import torch and gsplat only inside the functions that use them.
7. THE test suite SHALL import every module under `pipeline/` and fail if torch or gsplat is loaded as a result.
8. IF `REVENANT_DESK_VIDEO` is unset, or names a path that is not an existing regular file, THEN THE test suite SHALL skip the desk video test and give the reason in the skip report.
9. WHERE the environment variable `REVENANT_SLOW_TESTS` equals `1`, THE test suite SHALL write a synthetic Splat_PLY of the Gaussian_Cap Gaussians at SH degree 3 and run the clean and check steps on it. It SHALL pass only when each child process's recorded peak resident memory is at or below the peak memory budget. Otherwise it SHALL skip this test and give the reason.
10. THE test suite SHALL check the chunk-invariance property of Requirement 13.15 with Hypothesis.

## Decisions

1. **Output layout:** runs go in `outputs/<commit>/` for now. A place level comes with
   registration, and this spec's tasks update `structure.md` to match.
2. **Ready to train:** the CLI exits with status 3.
3. **Solve check:** the Solve_Check keeps the Largest_Group only.
4. **Steering extras:** trimming still ends, dropping jolts, camera-fixed masks and
   level-and-centre are deferred to a later spec.
5. **Minimum Gaussians:** 50,000, to be reset from the first real desk-video run.
6. **Training:** H100 for 15,000 steps.
7. **Clean and check:** both run on the Mac in chunked child processes, within a 1.5 GB
   peak memory budget. Training is capped at 3M Gaussians so the Mac can clean the result.
8. **Reruns:** a run with the same video reuses the finished cameras step; a different video
   under an existing Commit_Name is refused.
9. **Calibrator failure:** a `view_graph_calibrator` failure falls back to `mapper`.
10. **Cell and Paint:** the Cell edge and Paint definitions are proposals, to be checked on
    the first real run.
11. **Unfinished cameras:** a same-video rerun after an unfinished cameras step redoes the
    frames and cameras steps.
12. **Masks:** this spec has no masks.
