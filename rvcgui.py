import random
import string
from tkinter import filedialog
import soundfile as sf
import tkinter as tk
import customtkinter as ctk

import os
import sys
import torch
import warnings
import customtkinter as ctk

now_dir = os.getcwd()
sys.path.append(now_dir)
tmp = os.path.join(now_dir, "TEMP")
os.makedirs(os.path.join(now_dir, "models"), exist_ok=True)
os.makedirs(os.path.join(now_dir, "output"), exist_ok=True)
os.environ["TEMP"] = tmp
warnings.filterwarnings("ignore")
torch.manual_seed(114514)

from vc_infer_pipeline import VC
from fairseq import checkpoint_utils
from scipy.io import wavfile
from my_utils import load_audio
from infer_pack.models import SynthesizerTrnMs256NSFsid, SynthesizerTrnMs256NSFsid_nono
from infer_pack.modelsv2 import SynthesizerTrnMs768NSFsid_nono, SynthesizerTrnMs768NSFsid
from multiprocessing import cpu_count
import threading
from time import sleep
from time import sleep
import traceback
import numpy as np
import subprocess
import zipfile
from config import Config

config = Config()



def extract_model_from_zip(zip_path, output_dir):
    # Extract the folder name from the zip file path
    folder_name = os.path.splitext(os.path.basename(zip_path))[0]

    # Create a folder with the same name as the zip file inside the output directory
    output_folder = os.path.join(output_dir, folder_name)
    os.makedirs(output_folder, exist_ok=True)

    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        for member in zip_ref.namelist():
            if (member.endswith('.pth') and not (os.path.basename(member).startswith("G_") or os.path.basename(member).startswith("D_")) and zip_ref.getinfo(member).file_size < 200*(1024**2)) or (member.endswith('.index') and not (os.path.basename(member).startswith("trained"))):
                # Extract the file to the output folder
                zip_ref.extract(member, output_folder)

                # Move the file to the top level of the output folder
                file_path = os.path.join(output_folder, member)
                new_path = os.path.join(output_folder, os.path.basename(file_path))
                os.rename(file_path, new_path)

    print(f"Model files extracted to folder: {output_folder}")
    
    
def play_audio(file_path):
    if sys.platform == 'win32':
        audio_file = os.path.abspath(file_path)
        subprocess.call(['start', '', audio_file], shell=True)
    elif sys.platform == 'darwin':
        audio_file = 'path/to/audio/file.wav'
        subprocess.call(['open', audio_file])
    elif sys.platform == 'linux':
        audio_file = 'path/to/audio/file.wav'
        subprocess.call(['xdg-open', audio_file])

def get_full_path(path):
    return os.path.abspath(path)

hubert_model = None
device = config.device
print(device)
is_half = config.is_half

# ---- Max quality mode ----
# Normal mode uses what config.py picked for this GPU (fp16 + 60 s chunks on an RTX 3060).
# Max quality forces full precision, more context around each chunk and bigger chunks.
from vc_infer_pipeline import MAX_QUALITY_CHUNKS, MAX_QUALITY_NPROBE, VOICE_TARGETS
from learner import Learner
learner_obj = Learner()        # learns from your section ratings (learning/ratings.jsonl)
last_sections_path = None      # sections file of the most recent conversion, for "Rate last conversion"
DEFAULT_CFG = (config.is_half, config.x_pad, config.x_query, config.x_center, config.x_max)
current_max_quality = None


def apply_quality_mode(max_q):
    global current_max_quality, is_half
    if max_q == current_max_quality:
        return
    if max_q:
        config.is_half = False
        config.x_pad, config.x_query, config.x_center, config.x_max = MAX_QUALITY_CHUNKS
    else:
        (config.is_half, config.x_pad, config.x_query,
         config.x_center, config.x_max) = DEFAULT_CFG
    if "cpu" in str(config.device):
        config.is_half = False
    is_half = config.is_half
    first_time = current_max_quality is None
    current_max_quality = max_q
    print("Quality mode: %s (%s)" % ("MAX" if max_q else "normal", "fp16" if is_half else "fp32"))
    if not first_time and "pth_file_path" in globals():
        if hubert_model is not None:
            load_hubert()
        get_vc(pth_file_path, 0)

def load_hubert():
    global hubert_model
    models, _, _ = checkpoint_utils.load_model_ensemble_and_task(
        ["hubert_base.pt"],
        suffix="",
    )
    hubert_model = models[0]
    hubert_model = hubert_model.to(config.device)
    if is_half:
        hubert_model = hubert_model.half()
    else:
        hubert_model = hubert_model.float()
    hubert_model.eval()


def vc_single(
    sid,
    input_audio,
    f0_up_key,
    f0_file,
    f0_method,
    file_index,
    index_rate,
    crepe_hop_length,
    output_path=None,
):  # spk_item, input_audio0, vc_transform0,f0_file,f0method0
    global tgt_sr, net_g, vc, hubert_model
    if input_audio is None:
        return "You need to upload an audio", None
    f0_up_key = int(f0_up_key)
    try:
        audio = load_audio(input_audio, 16000)
        times = [0, 0, 0]
        if hubert_model == None:
            load_hubert()
        if_f0 = cpt.get("f0", 1)
        file_index = (
            file_index.strip(" ")
            .strip('"')
            .strip("\n")
            .strip('"')
            .strip(" ")
            .replace("trained", "added")
        )  # 防止小白写错，自动帮他替换掉
     
        audio_opt = vc.pipeline(
            hubert_model,
            net_g,
            sid,
            audio,
            times,
            f0_up_key,
            f0_method,
            file_index,
            # file_big_npy,
            index_rate,
            if_f0,
            version,
            crepe_hop_length,
            None,
        )
        print(
            "npy: ", times[0], "s, f0: ", times[1], "s, infer: ", times[2], "s", sep=""
        )

        if output_path is not None:
            sf.write(output_path, audio_opt, tgt_sr, format='WAV')

        return "Success", (tgt_sr, audio_opt)
    except:
        info = traceback.format_exc()
        print(info)
        return info, (None, None)


def vc_multi(
    sid,
    dir_path,
    opt_root,
    paths,
    f0_up_key,
    f0_method,
    file_index,
    index_rate,
):
    try:
        dir_path = (
            dir_path.strip(" ").strip('"').strip("\n").strip('"').strip(" ")
        )  # 防止小白拷路径头尾带了空格和"和回车
        opt_root = opt_root.strip(" ").strip(
            '"').strip("\n").strip('"').strip(" ")
        os.makedirs(opt_root, exist_ok=True)
        try:
            if dir_path != "":
                paths = [os.path.join(dir_path, name)
                         for name in os.listdir(dir_path)]
            else:
                paths = [path.name for path in paths]
        except:
            traceback.print_exc()
            paths = [path.name for path in paths]
        infos = []
        for path in paths:
            info, opt = vc_single(
                sid,
                path,
                f0_up_key,
                None,
                f0_method,
                file_index,
                index_rate,
            )
            if info == "Success":
                try:
                    tgt_sr, audio_opt = opt
                    wavfile.write(
                        "%s/%s" % (opt_root, os.path.basename(path)
                                   ), tgt_sr, audio_opt
                    )
                except:
                    info = traceback.format_exc()
            infos.append("%s->%s" % (os.path.basename(path), info))
            yield "\n".join(infos)
        yield "\n".join(infos)
    except:
        yield traceback.format_exc()


# 一个选项卡全局只能有一个音色
def get_vc(weight_root, sid):
    global n_spk, tgt_sr, net_g, vc, cpt, version
    if sid == "" or sid == []:
        global hubert_model
        if hubert_model != None:  # 考虑到轮询, 需要加个判断看是否 sid 是由有模型切换到无模型的
            print("clean_empty_cache")
            del net_g, n_spk, vc, hubert_model, tgt_sr  # ,cpt
            hubert_model = net_g = n_spk = vc = hubert_model = tgt_sr = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            ###楼下不这么折腾清理不干净
            if_f0 = cpt.get("f0", 1)
            version = cpt.get("version", "v1")
            if version == "v1":
                if if_f0 == 1:
                    net_g = SynthesizerTrnMs256NSFsid(
                        *cpt["config"], is_half=config.is_half
                    )
                else:
                    net_g = SynthesizerTrnMs256NSFsid_nono(*cpt["config"])
            elif version == "v2":
                if if_f0 == 1:
                    net_g = SynthesizerTrnMs768NSFsid(
                        *cpt["config"], is_half=config.is_half
                    )
                else:
                    net_g = SynthesizerTrnMs768NSFsid_nono(*cpt["config"])
            del net_g, cpt
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            cpt = None
        return {"visible": False, "__type__": "update"}
    person = (weight_root)
    print("loading %s" % person)
    cpt = torch.load(person, map_location="cpu")
    tgt_sr = cpt["config"][-1]
    cpt["config"][-3] = cpt["weight"]["emb_g.weight"].shape[0]  # n_spk
    if_f0 = cpt.get("f0", 1)
    version = cpt.get("version", "v1")
    if version == "v1":
        if if_f0 == 1:
            net_g = SynthesizerTrnMs256NSFsid(*cpt["config"], is_half=config.is_half)
        else:
            net_g = SynthesizerTrnMs256NSFsid_nono(*cpt["config"])
    elif version == "v2":
        if if_f0 == 1:
            net_g = SynthesizerTrnMs768NSFsid(*cpt["config"], is_half=config.is_half)
        else:
            net_g = SynthesizerTrnMs768NSFsid_nono(*cpt["config"])
    del net_g.enc_q
    print(net_g.load_state_dict(cpt["weight"], strict=False))
    net_g.eval().to(config.device)
    if config.is_half:
        net_g = net_g.half()
    else:
        net_g = net_g.float()
    vc = VC(tgt_sr, config)
    n_spk = cpt["config"][-3]
    return {"visible": True, "maximum": n_spk, "__type__": "update"}


def clean():
    return {"value": "", "__type__": "update"}


def if_done(done, p):
    while 1:
        if p.poll() == None:
            sleep(0.5)
        else:
            break
    done[0] = True


def if_done_multi(done, ps):
    while 1:
        # poll==None代表进程未结束
        # 只要有一个进程未结束都不停
        flag = 1
        for p in ps:
            if p.poll() == None:
                flag = 0
                sleep(0.5)
                break
        if flag == 1:
            break
    done[0] = True


# window


def outputkey(length=5):
    # generate all possible characters
    characters = string.ascii_letters + string.digits
    return ''.join(random.choices(characters, k=length))
# choose `length` characters randomly from the list and join them into a string

def refresh_model_list():
    global model_folders
    model_folders = [f for f in os.listdir(models_dir) if os.path.isdir(os.path.join(
    models_dir, f)) and any(f.endswith(".pth") for f in os.listdir(os.path.join(models_dir, f)))]
    model_list.configure(values=model_folders)
    model_list.update()
    backing_model_menu.configure(values=["Same as lead"] + model_folders)
    for m in singer_menus:
        m.configure(values=SINGER_FIXED + model_folders)

def browse_zip():
    global zip_file
    zip_file = filedialog.askopenfilename(
        initialdir=os.getcwd(),
        title="Select file",
        filetypes=(("zip files", "*.zip"), ("all files", "*.*")),
    )
    extract_model_from_zip(zip_file, models_dir)
    refresh_model_list()
    
def get_output_path(file_path):
    
    if not os.path.exists(file_path):
        # change the file extension to .wav
        
        return file_path  # File path does not exist, return as is

    # Split file path into directory, base filename, and extension
    dir_name, file_name = os.path.split(file_path)
    file_name, file_ext = os.path.splitext(file_name)
    file_ext = ".wav"  # output is always written as WAV (song mode / learning need a real .wav)

    # Initialize index to 1
    index = 1

    # Increment index until a new file path is found
    while True:
        new_file_name = f"{file_name}_RVC_{index}{file_ext}"
        new_file_path = os.path.join(dir_name, new_file_name)
        if not os.path.exists(new_file_path):
            # change the file extension to .wav
            new_file_path = os.path.splitext(new_file_path)[0] + ".wav"
            return new_file_path  # Found new file path, return it
        index += 1
    
def on_button_click():
    output_audio_frame.pack_forget()
    result_state.pack_forget()
    run_button.configure(state="disabled")

    # Get values from user input widgets
    sid = sid_entry.get()
    input_audio = input_audio_entry.get()
    f0_pitch = round(f0_pitch_entry.get())
    crepe_hop_length = round((crepe_hop_length_entry.get()) * 64)
    f0_file = None
    f0_method = f0_method_entry.get()
    file_index = file_index_entry.get()
    # file_big_npy = file_big_npy_entry.get()
    index_rate = round(index_rate_entry.get(),2)
    global output_file
    output_file = get_output_path(input_audio)
    print("sid: ", sid, "input_audio: ", input_audio, "f0_pitch: ", f0_pitch, "f0_file: ", f0_file, "f0_method: ", f0_method,
          "file_index: ", file_index, "file_big_npy: ", "index_rate: ", index_rate, "output_file: ", output_file)
    # Call the vc_single function with the user input values
    if model_loaded == True and os.path.isfile(input_audio):
        try:
            loading_frame.pack(padx=10, pady=10)
            loading_progress.start()
            max_q = max_quality_var.get()
            apply_quality_mode(max_q)  # reloads the models if the precision changed
            vc.octave_fix = "down" if octave_fix_var.get() else "off"
            vc.index_nprobe = MAX_QUALITY_NPROBE if max_q else 1
            vc.protect = round(protect_entry.get(), 2)
            vc.rms_mix_rate = round(rms_mix_entry.get(), 2)
            vc.auto_pitch = auto_pitch_var.get()
            vc.auto_step = 12 if keep_key_var.get() else 1
            vc.per_phrase = per_phrase_var.get()
            vc.target_hz = VOICE_TARGETS[target_voice_menu.get().lower()]
            vc.formant_ratio = round(formant_entry.get(), 2)
            vc.silence_skip = silence_skip_var.get()
            if max_q:
                if f0_method == "rmvpe":
                    f0_method = "hybrid"  # RMVPE + crepe, merged
                elif f0_method in ("crepe", "crepe-tiny"):
                    crepe_hop_length = min(crepe_hop_length, 64)
            print("Quality: %s | method: %s | protect: %s | volume envelope: %s | index nprobe: %s"
                  % ("MAX" if max_q else "normal", f0_method, vc.protect, vc.rms_mix_rate, vc.index_nprobe))

            if song_mode_var.get() or full_song_var.get():
                result = run_song_mode(input_audio, output_file, f0_pitch, f0_method, file_index,
                                       index_rate, crepe_hop_length)
            elif learn_mode_value() != "off":
                result = run_learning_convert(input_audio, output_file, f0_pitch, f0_method, file_index,
                                              index_rate, crepe_hop_length)
            else:
                result, audio_opt = vc_single(
                    0, input_audio, f0_pitch, None, f0_method, file_index, index_rate,crepe_hop_length, output_file)
            # output_label.configure(text=result + "\n saved at" + output_file)
            print(os.path.join(output_file))
            if os.path.exists(output_file) and os.path.getsize(output_file) > 0:
              print(output_file) 
              
              run_button.configure(state="enabled")
              message = result
              result_state.configure(text_color="green")
              last_output_file.configure(text=output_file)
              output_audio_frame.pack(padx=10, pady=10)
            else: 
              message = result
              result_state.configure(text_color="red")

        except Exception as e:
            print(e)
            message = "Voice conversion failed", e

    # Update the output label with the result
       # output_label.configure(text=result + "\n saved at" + output_file)

        run_button.configure(state="enabled")
    else:
        message = "Please select a model and input audio file"
        run_button.configure(state="enabled")
        result_state.configure(text_color="red")

    loading_progress.stop()
    loading_frame.pack_forget()
    result_state.pack(padx=10, pady=10, side="top")
    result_state.configure(text=message)


def model_pth_in_folder(folder):
    d = os.path.join(models_dir, folder)
    pths = [f for f in os.listdir(d) if f.endswith(".pth") and not f.startswith(("G_", "D_"))
            and os.path.getsize(os.path.join(d, f)) < 200 * (1024 ** 2)]
    return os.path.join(d, pths[0]) if pths else None


LEARN_MODES = {"Explore (try variations)": "explore", "Use best known": "best", "Off": "off"}


def learn_mode_value():
    return LEARN_MODES.get(learn_mode_menu.get(), "off")


def remember_sections(out_file):
    """Point "Rate last conversion" at this conversion's sections file, if it has one."""
    global last_sections_path
    import sectioned
    p = sectioned.sections_json_path(out_file)
    if os.path.isfile(p):
        last_sections_path = p
        root.after(0, update_learn_status)


def run_learning_convert(input_audio, out_file, f0_pitch, f0_method, file_index, index_rate, crepe_hop_length):
    """Normal conversion, section by section, so it can be rated and learned from."""
    import sectioned
    global hubert_model
    try:
        if hubert_model is None:
            load_hubert()
        file_index = file_index.strip(" ").strip('"').strip("\n").strip('"').strip(" ").replace("trained", "added")
        bundle = {"net_g": net_g, "vc": vc, "tgt_sr": tgt_sr, "if_f0": cpt.get("f0", 1),
                  "version": version, "index": file_index, "name": os.path.basename(pth_file_path)}
        audio = load_audio(input_audio, 16000)
        settings = dict(pitch=f0_pitch, method=f0_method, index_rate=index_rate, crepe_hop=crepe_hop_length)
        y, recs = sectioned.convert_sectioned(bundle, hubert_model, audio, settings, learner_obj,
                                              learn_mode_value(), part="lead")
        sf.write(out_file, y, tgt_sr, subtype="PCM_16")
        sectioned.write_sections_json(sectioned.sections_json_path(out_file), input_audio, out_file,
                                      recs, learn_mode_value())
        remember_sections(out_file)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return "Success (%d sections - rate them to teach it)" % len(recs)
    except Exception:
        print(traceback.format_exc())
        return "Conversion failed - see console"


def update_learn_status():
    learn_status_label.configure(text="Learned from %d rated sections in %d conversions" % (
        learner_obj.n_rated, learner_obj.n_sessions))
    rate_last_button.configure(state="normal" if last_sections_path else "disabled")


def open_rating(path):
    import rating_window
    try:
        rating_window.open_rating_window(root, path, learner_obj, on_saved=lambda n: update_learn_status())
    except Exception:
        print(traceback.format_exc())


def rate_last():
    if last_sections_path:
        open_rating(last_sections_path)


def rate_other():
    p = filedialog.askopenfilename(title="Pick the .sections.json next to a converted file",
                                   filetypes=[("Sections", "*.sections.json"), ("All files", "*.*")])
    if p:
        open_rating(p)


def run_song_mode(input_audio, out_file, f0_pitch, f0_method, file_index, index_rate, crepe_hop_length):
    """Song mode: lead/backing split, reverb+echo removed and restored, parts converted separately."""
    import song_pipeline
    global hubert_model
    try:
        if hubert_model is None:
            load_hubert()
        file_index = file_index.strip(" ").strip('"').strip("\n").strip('"').strip(" ").replace("trained", "added")
        lead_bundle = {"net_g": net_g, "vc": vc, "tgt_sr": tgt_sr, "if_f0": cpt.get("f0", 1),
                       "version": version, "index": file_index, "name": os.path.basename(pth_file_path)}
        backing_choice = backing_mode_menu.get()
        backing_mode = {"Convert": "convert", "Keep original": "keep", "Remove": "remove"}[backing_choice]
        backing_bundle = None
        backing_pth = None
        other = backing_model_menu.get()
        if backing_mode == "convert" and other != "Same as lead":
            pth = model_pth_in_folder(other)
            if pth and os.path.normpath(pth) != os.path.normpath(pth_file_path):
                print("Backing vocals use model:", pth)
                backing_bundle = song_pipeline.load_rvc_bundle(pth, config)
                backing_pth = pth
        # several backing singers, each with their own model
        n_singers = SINGER_COUNTS[singers_menu.get()]
        singer_choices = None
        if song_mode_var.get() and backing_mode == "convert" and n_singers != 1:
            singer_choices = []
            loaded = {}
            for i in range(4 if n_singers == 0 else n_singers):
                v = singer_menus[i].get()
                if v == "Same as backing model":
                    singer_choices.append(None)
                elif v == "Keep original":
                    singer_choices.append("keep")
                elif v == "Remove":
                    singer_choices.append("remove")
                else:
                    pth = model_pth_in_folder(v)
                    if not pth:
                        singer_choices.append(None)
                    elif os.path.normpath(pth) == os.path.normpath(pth_file_path):
                        singer_choices.append(lead_bundle)
                    elif backing_pth and os.path.normpath(pth) == os.path.normpath(backing_pth):
                        singer_choices.append(backing_bundle)
                    else:
                        if pth not in loaded:
                            print("Backing singer %d uses model: %s" % (i + 1, pth))
                            loaded[pth] = song_pipeline.load_rvc_bundle(pth, config)
                        singer_choices.append(loaded[pth])
        settings = dict(pitch=f0_pitch, method=f0_method, index_rate=index_rate, crepe_hop=crepe_hop_length)
        song = song_mode_var.get()
        full = full_song_var.get()
        song_pipeline.convert_song(
            input_audio, out_file, lead_bundle, hubert_model, settings, config.device,
            backing_mode=backing_mode, backing_bundle=backing_bundle,
            dereverb=song and dereverb_var.get(), restore_reverb=song and restore_reverb_var.get(),
            dereverb_backing=song and dereverb_backing_var.get(),
            learn_mode=learn_mode_value(), learner=learner_obj,
            write_stems=save_stems_var.get(), full_song=full, split_backing=song,
            backing_singers=n_singers if song else 1, singer_choices=singer_choices)
        del backing_bundle, singer_choices
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        remember_sections(out_file)
        return "Success (%s)" % ("full song" if full and not song else "full song, song mode" if full else "song mode")
    except RuntimeError as e:
        if "not installed" in str(e):
            print(e)
            return "Full-song splitting is not installed - run download_models.bat"
        print(traceback.format_exc())
        return "Song mode failed - see console"
    except Exception:
        info = traceback.format_exc()
        print(info)
        return "Song mode failed - see console"


def browse_file():
    filepath = filedialog.askopenfilename (
        filetypes=[("Audio Files", ["*.wav", "*.mp3", "*.flac", "*.ogg", "*.m4a"]), ("All files", "*.*")])
    filepath = os.path.normpath(filepath)  # Normalize file path
    input_audio_entry.delete(0, tk.END)
    input_audio_entry.insert(0, filepath)



def start_processing():

    t = threading.Thread(target=on_button_click)
    t.start()


# Create tkinter window and widgets
root = ctk.CTk()
ctk.set_appearance_mode("dark")
root.title("RVC GUI")
# Get screen dimensions
screen_width = root.winfo_screenwidth()
screen_height = root.winfo_screenheight()

# Set GUI dimensions as a percentage of screen size

gui_height = int(screen_height * 0.85)  # 80% of screen height
gui_dimensions = f"900x{gui_height}"

root.geometry(gui_dimensions)
root.resizable(True, True)

model_loaded = False


def selected_model(choice):
    file_index_entry.delete(0, ctk.END)
    model_dir = os.path.join(models_dir, choice)
    pth_files = [f for f in os.listdir(model_dir) if os.path.isfile(os.path.join(model_dir, f)) 
                 and f.endswith(".pth") and not (f.startswith("G_") or f.startswith("D_"))
                 and os.path.getsize(os.path.join(model_dir, f)) < 200*(1024**2)]
    
    if pth_files:
        global pth_file_path
        pth_file_path = os.path.join(model_dir, pth_files[0])
        npy_files = [f for f in os.listdir(model_dir) if os.path.isfile(os.path.join(model_dir, f)) 
                     and f.endswith(".index")]
        if npy_files:
            npy_files_dir = [os.path.join(model_dir, f) for f in npy_files]
            if len(npy_files_dir) == 1:
                index_file = npy_files_dir[0]
                print(f".pth file directory: {pth_file_path}")
                print(f".index file directory: {index_file}")
                file_index_entry.insert(0, os.path.normpath(index_file))
            else:
                print(f"Incomplete set of .index files found in {model_dir}")
        else:
            print(f"No .index files found in {model_dir}")
        get_vc(pth_file_path, 0)
        global model_loaded
        model_loaded = True
    else:
        print(f"No eligible .pth files found in {model_dir}")


def index_slider_event(value):
    index_rate_label.configure(
        text='Feature retrieval rate: %s' % round(value, 2))
   # print(value)


def pitch_slider_event(value):
    f0_pitch_label.configure(text='Pitch: %s' % round(value))
  #  print(value)
  
def crepe_hop_length_slider_event(value):
    crepe_hop_length_label.configure(text='crepe hop: %s' % round((value) * 64))
  #  print(value)


# hide crepe hop length slider if crepe is not selected
def crepe_hop_length_slider_visibility(value):
    if value == "crepe" or value == "crepe-tiny":
        crepe_hop_length_label.grid(row=2, column=0, padx=10, pady=5, )
        crepe_hop_length_entry.grid(row=2, column=1, padx=10, pady=5, )
    else:
        crepe_hop_length_label.grid_remove()
        crepe_hop_length_entry.grid_remove()

def update_config(selected):
    global device, is_half  # declare newconfig as a global variable
    if selected == "GPU":
        device = "cuda:0"
       # is_half = True
    else:
        if torch.backends.mps.is_available():
         device = "mps"
       #  is_half = False
        else: 
            device = "cpu"
            is_half = False

    config.device = device
    config.is_half = is_half
    

    if "pth_file_path" in globals():
        load_hubert()
        get_vc(pth_file_path, 0)


models_dir = "./models"
model_folders = [f for f in os.listdir(models_dir) if os.path.isdir(os.path.join(
    models_dir, f)) and any(f.endswith(".pth") for f in os.listdir(os.path.join(models_dir, f)))]


master_frame = ctk.CTkFrame(master=root, height=500)
master_frame.pack(padx=5, pady=5)


left_frame = ctk.CTkFrame(master=master_frame, )
left_frame.grid(row=0, column=0, padx=10,  pady=10, sticky="nsew")

right_frame = ctk.CTkFrame(master=master_frame, )
right_frame.grid(row=0, column=1, pady=10, padx=10, sticky="nsew")


inputpath_frame = ctk.CTkFrame(master=left_frame)
inputpath_frame.grid(row=0, column=0, padx=15, pady=10, sticky="nsew")


output_audio_frame = ctk.CTkFrame(master=root)

select_model_frame = ctk.CTkFrame(left_frame)
select_model_frame.grid(row=1, column=0, padx=15, pady=10, sticky="nsew")

pitch_frame = ctk.CTkFrame(left_frame)
pitch_frame.grid(row=3, column=0, padx=10, pady=5, sticky="nsew")



# Get the list of .pth files in the models directory



sid_label = ctk.CTkLabel(select_model_frame, text="Speaker ID:")
sid_entry = ctk.CTkEntry(select_model_frame)
sid_entry.insert(0, "0")
sid_entry.configure(state="disabled")

# intiilizing model select widget
select_model = ctk.StringVar(value="Select a model")
model_list = ctk.CTkOptionMenu(select_model_frame, values=model_folders,
                               command=selected_model,
                               variable=select_model
                               )

# intiilizing audio file input widget
input_audio_label = ctk.CTkLabel(inputpath_frame, text="Input audio file:")
browse_button = ctk.CTkButton(
    inputpath_frame, text="Browse", command=browse_file)
input_audio_entry = ctk.CTkEntry(inputpath_frame)

#  intiilizing pitch widget
f0_pitch_label = ctk.CTkLabel(pitch_frame, text="Pitch: 0")
f0_pitch_entry = ctk.CTkSlider(
    pitch_frame, from_=-20, to=20, number_of_steps=100, command=pitch_slider_event, )
f0_pitch_entry.set(0)

#  intiilizing crepe hop length widget
crepe_hop_length_label = ctk.CTkLabel(pitch_frame, text="crepe hop: 128")
crepe_hop_length_entry = ctk.CTkSlider(
    pitch_frame, from_=1, to=8, number_of_steps=7, command=crepe_hop_length_slider_event)
crepe_hop_length_entry.set(2)

# intiilizing f0 file widget
#f0_file_label = ctk.CTkLabel(right_frame, text="F0 file (Optional/Not Tested)")
#f0_file_entry = ctk.CTkEntry(right_frame, width=250)

# intiilizing f0 method widget
f0_method_label = ctk.CTkLabel(
    pitch_frame, text="F0 method")
f0_method_entry = ctk.CTkSegmentedButton(
    pitch_frame, height=40, values=["rmvpe", "dio", "pm","harvest", "crepe", "crepe-tiny" ], command=crepe_hop_length_slider_visibility)
f0_method_entry.set("rmvpe")

# Octave guard: repairs stretches where the pitch tracker dropped an octave
octave_fix_var = ctk.BooleanVar(value=True)
octave_fix_checkbox = ctk.CTkCheckBox(
    pitch_frame, text="Fix octave drops", variable=octave_fix_var)

# Max quality: fp32, RMVPE+crepe pitch, wider index search, bigger chunks (slower)
max_quality_var = ctk.BooleanVar(value=True)
max_quality_checkbox = ctk.CTkCheckBox(
    pitch_frame, text="Max quality (slower)", variable=max_quality_var)

# ---- Song mode: lead/backing split, reverb+echo removed and restored ----
song_frame = ctk.CTkFrame(master_frame)
FULL_SONG_MODEL = os.path.join(now_dir, "models_sep", "inst_gaboxFlowersV10.ckpt")
full_song_var = ctk.BooleanVar(value=False)
full_song_checkbox = ctk.CTkCheckBox(
    song_frame, variable=full_song_var,
    text="Input is a full song that wasn't split into vocals and instrumental" + (
        "" if os.path.isfile(FULL_SONG_MODEL) else "\n- not installed: run download_models.bat"))
song_mode_var = ctk.BooleanVar(value=True)
song_mode_checkbox = ctk.CTkCheckBox(
    song_frame, text="Song mode (backing vocals, reverb, echo, several singers)", variable=song_mode_var)
backing_label = ctk.CTkLabel(song_frame, text="Backing vocals:")
backing_mode_menu = ctk.CTkOptionMenu(song_frame, values=["Convert", "Keep original", "Remove"])
backing_mode_menu.set("Convert")
backing_model_label = ctk.CTkLabel(song_frame, text="Backing voice model:")
backing_model_menu = ctk.CTkOptionMenu(song_frame, values=["Same as lead"] + model_folders)
backing_model_menu.set("Same as lead")
# several backing singers: the backing stem (never the lead) is split into one layer per singer,
# numbered from the highest voice to the lowest, and each can get its own model
SINGER_COUNTS = {"1 (one part, one model)": 1, "Auto-detect": 0, "2": 2, "3": 3, "4": 4}
SINGER_FIXED = ["Same as backing model", "Keep original", "Remove"]
singers_label = ctk.CTkLabel(song_frame, text="Backing singers:")


def on_singers_change(choice=None):
    k = SINGER_COUNTS[singers_menu.get()]
    rows = 4 if k == 0 else (k if k > 1 else 0)
    for i, (lab, menu) in enumerate(zip(singer_labels, singer_menus)):
        if i < rows:
            lab.grid(padx=(25, 10), pady=5, row=5 + i, column=0, sticky="w")
            menu.grid(padx=10, pady=5, row=5 + i, column=1)
        else:
            lab.grid_remove()
            menu.grid_remove()
    if choice is not None:  # resize the window to fit
        root.update_idletasks()
        tk.Tk.geometry(root, "")


singers_menu = ctk.CTkOptionMenu(song_frame, values=list(SINGER_COUNTS), command=on_singers_change)
singers_menu.set("1 (one part, one model)")
singer_labels, singer_menus = [], []
for _i in range(4):
    singer_labels.append(ctk.CTkLabel(
        song_frame, text="Singer %d%s:" % (_i + 1, " (highest voice)" if _i == 0 else "")))
    _m = ctk.CTkOptionMenu(song_frame, values=SINGER_FIXED + model_folders)
    _m.set("Same as backing model")
    singer_menus.append(_m)
dereverb_var = ctk.BooleanVar(value=True)
dereverb_checkbox = ctk.CTkCheckBox(song_frame, text="Remove reverb/echo from the lead before converting", variable=dereverb_var)
restore_reverb_var = ctk.BooleanVar(value=True)
restore_reverb_checkbox = ctk.CTkCheckBox(
    song_frame, text="Put the lead's original reverb/echo back afterwards", variable=restore_reverb_var)
dereverb_backing_var = ctk.BooleanVar(value=False)
dereverb_backing_checkbox = ctk.CTkCheckBox(
    song_frame, text="Also remove reverb from backing (can thin out harmonies)", variable=dereverb_backing_var)
learn_header = ctk.CTkLabel(song_frame, text="Learning from your ratings", font=("Arial", 14, "bold"))
learn_mode_label = ctk.CTkLabel(song_frame, text="Settings per section:")
learn_mode_menu = ctk.CTkOptionMenu(song_frame, values=list(LEARN_MODES.keys()))
learn_mode_menu.set("Off")  # one-pass conversion at full speed unless learning is switched on
rate_last_button = ctk.CTkButton(song_frame, text="Rate last conversion...", command=rate_last, state="disabled")
rate_other_button = ctk.CTkButton(song_frame, text="Rate a conversion...", command=rate_other)
learn_status_label = ctk.CTkLabel(song_frame, text="", text_color="#8A8A8A")
save_stems_var = ctk.BooleanVar(value=False)
save_stems_checkbox = ctk.CTkCheckBox(song_frame, text="Also save all stems", variable=save_stems_var)

# Silence skip: input that stays flat for 0.4 s or longer comes out as true silence
silence_skip_var = ctk.BooleanVar(value=True)
silence_skip_checkbox = ctk.CTkCheckBox(
    pitch_frame, text="Keep silent parts silent (flat for 0.4 s or longer)", variable=silence_skip_var)

# ---- Voice type matching (e.g. baritone -> female) ----
voice_frame = ctk.CTkFrame(left_frame)
# Auto pitch: measure the singer's pitch and pick the transpose; the Pitch slider becomes an extra offset
auto_pitch_var = ctk.BooleanVar(value=True)
auto_pitch_checkbox = ctk.CTkCheckBox(
    voice_frame, text="Auto pitch to:", variable=auto_pitch_var)
target_voice_menu = ctk.CTkOptionMenu(voice_frame, values=["Female", "Male", "Child"])
target_voice_menu.set("Female")
# Per phrase: switch whole octaves at pauses when the singer changes register
per_phrase_var = ctk.BooleanVar(value=True)
per_phrase_checkbox = ctk.CTkCheckBox(
    voice_frame, text="Follow register changes per phrase", variable=per_phrase_var)
# Whole octaves only, so a converted song stays in key with its instrumental
keep_key_var = ctk.BooleanVar(value=True)
keep_key_checkbox = ctk.CTkCheckBox(
    voice_frame, text="Whole octaves only (keeps songs in key)", variable=keep_key_var)
# Formant pre-shift: >1 makes the input's vocal tract sound smaller (more female) before conversion
formant_label = ctk.CTkLabel(voice_frame, text="Formant shift: 1.00 (off)")
formant_entry = ctk.CTkSlider(
    voice_frame, from_=0.8, to=1.3, number_of_steps=50,
    command=lambda v: formant_label.configure(
        text="Formant shift: %.2f%s" % (v, " (off)" if abs(v - 1) < 0.005 else "")))
formant_entry.set(1.0)

# intiilizing index file widget
file_index_label = ctk.CTkLabel(right_frame, text=".index File (Recommended)")
file_index_entry = ctk.CTkEntry(right_frame, width=250)

# intiilizing big npy file widget



# intiilizing index rate widget
index_rate_entry = ctk.CTkSlider(
    right_frame, from_=0, to=1, number_of_steps=20, command=index_slider_event, )
index_rate_entry.set(1.0)
index_rate_label = ctk.CTkLabel(
    right_frame, text="Feature retrieval rate: 1.0" )

# Protect breaths/consonants: 0.5 = off, lower = more of the source kept on unvoiced sounds
protect_label = ctk.CTkLabel(right_frame, text="Protect consonants/breaths: 0.3")
protect_entry = ctk.CTkSlider(
    right_frame, from_=0, to=0.5, number_of_steps=50,
    command=lambda v: protect_label.configure(
        text="Protect consonants/breaths: %s" % ("off" if v >= 0.5 else round(v, 2))))
protect_entry.set(0.3)

# Volume envelope: 1 = converted output's own loudness, lower = follow the input's dynamics
rms_mix_label = ctk.CTkLabel(right_frame, text="Volume envelope mix: 0.5")
rms_mix_entry = ctk.CTkSlider(
    right_frame, from_=0, to=1, number_of_steps=20,
    command=lambda v: rms_mix_label.configure(
        text="Volume envelope mix: %s" % ("1.0 (off)" if v >= 1 else round(v, 2))))
rms_mix_entry.set(0.5)

# intiilizing run button widget
run_button = ctk.CTkButton(
    left_frame, fg_color="green", hover_color="darkgreen", text="Convert", command=start_processing)

# intiilizing output label widget
output_label = ctk.CTkLabel(right_frame, text="")

# intiilizing Notes label widget
# Tips: a scrollable, read-only guide to every control (grid row 1, under all three columns)
TIPS_TEXT = r"""HOW TO USE - every control, top to bottom. Sliders: what moving them right (higher) and left (lower) does.

LEFT COLUMN
- Input audio file / Browse: the file to convert. Normally the vocals only; a whole song if "Input is a full song..." (right column) is ticked.
- Speaker ID: which voice of a multi-voice model to use. Leave at 0 for normal single-voice models.
- Select a model: the voice to convert into (folders in models\).
- F0 method: how the pitch of the input is detected. rmvpe = most reliable, fewest octave mistakes (recommended). harvest / crepe = good but slow. crepe-tiny = faster crepe. dio / pm = fast but often jump an octave.
- Pitch: transposes the result in semitones. Right = higher, left = lower; 12 = one octave. With "Auto pitch" on it is added on top of the automatic shift.
- Fix octave drops: repairs stretches where the pitch detection slipped an octave too low. Untick only if a line really jumps down an octave on purpose.
- Max quality (slower): full precision, rmvpe and crepe merged, wider index search, longer pieces. 2-4x slower; untick for quick previews.
- Keep silent parts silent: where the input is flat for 0.4 s or longer, the result is silent too (no invented noise). Shorter gaps, like breaths, are left alone.
- Auto pitch to (Female / Male / Child): measures the singer's pitch and picks the transpose so the result lands in that voice type's range. Pick the voice type of the model; untick when singer and model are already the same type.
- Whole octaves only: Auto pitch only moves in whole octaves, so a song stays in key with its instrumental. Untick for speech or vocals used on their own (then any semitone may be picked).
- Follow register changes per phrase: if the singer moves much higher or lower for a phrase, that phrase gets one octave less/more so it stays in the voice's range. Changes happen at pauses only.
- Formant shift: changes how big the vocal tract sounds to the model, without changing the pitch. Right (above 1.00) = smaller, brighter, more female/child-like - try 1.10-1.15 for male -> female. Left (below 1.00) = larger, darker, more male - ~0.90 for female -> male. 1.00 = off. Above ~1.25 it turns chipmunky.

MIDDLE COLUMN
- Import model from .zip: unpacks a model (.pth, ideally with its .index) into models\.
- Processing mode: GPU (fast, needs an Nvidia card) or CPU (slow).
- .index file: the model's feature file, made from its training recordings. Makes the result sound more like the target voice. Picked automatically when the model folder has one.
- Feature retrieval rate: how much of the voice is taken from the .index (the target's training recordings) instead of the input's own sounds. Right (up to 1.0) = closer to the target's timbre and accent, but a poor index can add slurring or artifacts. Left (down to 0) = clearer articulation, closer to the input, but less like the target. 0 = index not used. Only works with an .index selected.
- Protect consonants/breaths: for unvoiced sounds (s, t, k, breaths) the index can make them metallic. Left (lower) = more protection: those sounds use more of the input's own features and less of the index - clearer consonants and breaths. Right (higher) = less protection: they are treated like the rest of the voice. 0.5 = protection off. Only matters with an .index selected.
- Volume envelope mix: whose loudness the result follows. Right (1.0) = the loudness the model produced (off). Left (lower) = follows the input's loudness more closely - keeps the original's dynamics, accents and fades; 0 = exactly the input's loudness contour.

RIGHT COLUMN
- Input is a full song that wasn't split into vocals and instrumental: the GUI splits the song itself, converts the vocals and mixes the instrumental back in. Needs full-song splitting from download_models.bat.
- Song mode: for sung vocals with backing vocals, harmonies, reverb, echo or several singers. Splits lead and backing vocals, takes the reverb/echo off the lead, converts each part separately and puts the reverb back. Untick for plain speech or a single dry voice (faster).
- Backing vocals: Convert = backing vocals get converted too. Keep original = backing stays as it was. Remove = backing left out of the result.
- Backing voice model: "Same as lead", or another model for the backing voice / a second singer.
- Backing singers: 1 = all backing vocals are one part with one model. 2, 3 or 4 = the backing vocals (never the lead) are split into that many singers, each with their own menu. Auto-detect = it counts them itself (less reliable than telling it). Singer 1 is the highest voice, the last one the lowest. Downloads a model (about 0.3 GB) the first time. Works best for 2-3 singers; voices singing the same note at the same time can't be pulled apart. For songs where singers come and go, jump octaves or hand over without a pause, label the song once in the Singer Trainer (Singer-Trainer.bat) - this window then uses your labels for that song.
- Singer 1-4: what happens to each backing singer. Same as backing model = uses the model above. Keep original = that singer stays unconverted. Remove = that singer is left out. Or pick a model for that singer.
- Remove reverb/echo from the lead before converting: the model gets a dry voice, which avoids smeared, warbly results.
- Put the lead's original reverb/echo back afterwards: the measured reverb/echo is applied to the converted voice, so it sits in the mix like the original. Untick to keep the result dry.
- Also remove reverb from backing: off by default because it can thin out harmonies.
- Also save all stems: also writes every part (original, dry, reverb, converted, instrumental) to a "_stems" folder next to the result.
- Settings per section: Off = one pass, full speed. Explore = each section gets small setting variations so you can rate them and teach it. Use best known = uses what your ratings taught it.
- Rate last conversion / Rate a conversion: open the rating window - click a section to hear it, O plays the original, keys 1-5 rate it from 0 to 1."""
notes_label = ctk.CTkTextbox(master_frame, height=170, wrap="word", text_color="#9A9A9A")
notes_label.insert("1.0", TIPS_TEXT)
notes_label.configure(state="disabled")

# intiilizing loading progress bar widget

loading_frame = ctk.CTkFrame(master=root, width=200) 

laoding_label = ctk.CTkLabel(loading_frame, text="Converting..., If the window is not responding, Please wait.")
laoding_label.pack(padx=10, pady=10)
loading_progress = ctk.CTkProgressBar(master=loading_frame, width=200)
loading_progress.configure(mode="indeterminate")
loading_progress.pack(padx=10, pady=10)

# intiilizing result state label widget
result_state = ctk.CTkLabel(
    root, text="", height=50, width=100, corner_radius=10)

# intiilizing change device widget
change_device_label = ctk.CTkLabel( right_frame, text="Processing mode")
change_device = ctk.CTkSegmentedButton(
    right_frame, command=lambda value: update_config(value))
change_device.configure(
    values=["GPU", "CPU"])

if "cpu" in device.lower() or device.lower() == "cpu":
    change_device.set("CPU")
    change_device.configure(state="disabled")
   
else:
    change_device.set("GPU")

# intiilizing last output label & open output button widget
last_output_label = ctk.CTkLabel(output_audio_frame, text="Output path: ")
last_output_file = ctk.CTkLabel(output_audio_frame, text="", text_color="green")
open_output_button = ctk.CTkButton(output_audio_frame, text="Open", command=lambda: play_audio(output_file))

# intiilizing import models button widget
import_moodels_button = ctk.CTkButton(right_frame, fg_color="darkred", hover_color="black", corner_radius=20, text="Import model from .zip", command=browse_zip)



# button = ctk.CTkButton(root, text="Open Window", command=open_window)
# button.pack()



# Packing widgets into window
notes_label.grid(row=1, column=0, columnspan=3, padx=10, pady=(0, 10), sticky="ew")
change_device_label.grid(row=1, column=0, columnspan=2, padx=10, pady=5)
change_device.grid(row=2, column=0, columnspan=2, padx=10, pady=5)
last_output_label.grid( pady=10, row=0, column=0)
last_output_file.grid( pady=10, row=0, column=1)
open_output_button.grid(pady=10, row=1, column=0, columnspan=2)
import_moodels_button.grid(padx=10, pady=10, row=0, column=0)
model_list.grid(padx=10, pady=10, row=0, column=2)
sid_label.grid(padx=10, pady=10, row=0, column=0)
sid_entry.grid(padx=0, pady=10, row=0, column= 1)
browse_button.grid(padx=10, pady=10, row=0, column=2)
input_audio_label.grid(padx=10, pady=10, row=0, column=0)
input_audio_entry.grid(padx=10, pady=10, row=0, column=1)
f0_method_label.grid(padx=10, pady=10, row=0, column=0)
f0_method_entry.grid(padx=10, pady=10, row=0, column=1)
#crepe_hop_length_label.grid(padx=10, pady=10, row=1, column=0)
#crepe_hop_length_entry.grid(padx=10, pady=10, row=1, column=1)
f0_pitch_label.grid(padx=10, pady=10, row=3, column=0)
f0_pitch_entry.grid(padx=10, pady=10, row=3, column=1)
octave_fix_checkbox.grid(padx=10, pady=5, row=4, column=0)
max_quality_checkbox.grid(padx=10, pady=5, row=4, column=1)
silence_skip_checkbox.grid(padx=10, pady=5, row=5, column=0, columnspan=2, sticky="w")
#0_file_label.grid(padx=10, pady=10)
#f0_file_entry.grid(padx=10, pady=10)
file_index_label.grid(padx=10, pady=10)
file_index_entry.grid(padx=10, pady=10)


index_rate_label.grid(padx=10, pady=10)
index_rate_entry.grid(padx=10, pady=10)
voice_frame.grid(row=4, column=0, padx=10, pady=5, sticky="nsew")
auto_pitch_checkbox.grid(padx=10, pady=5, row=0, column=0, sticky="w")
target_voice_menu.grid(padx=10, pady=5, row=0, column=1)
keep_key_checkbox.grid(padx=10, pady=5, row=1, column=0, columnspan=2, sticky="w")
per_phrase_checkbox.grid(padx=10, pady=5, row=2, column=0, columnspan=2, sticky="w")
formant_label.grid(padx=10, pady=5, row=3, column=0)
formant_entry.grid(padx=10, pady=5, row=3, column=1)
run_button.grid(padx=30, pady=30, row=5, column=0, columnspan=2)
output_label.grid(padx=0, pady=10)
protect_label.grid(padx=10, pady=(10, 0))
protect_entry.grid(padx=10, pady=10)
rms_mix_label.grid(padx=10, pady=(10, 0))
rms_mix_entry.grid(padx=10, pady=10)
song_frame.grid(row=0, column=2, padx=10, pady=10, sticky="nsew")
full_song_checkbox.grid(padx=10, pady=5, row=0, column=0, columnspan=2, sticky="w")
song_mode_checkbox.grid(padx=10, pady=5, row=1, column=0, columnspan=2, sticky="w")
backing_label.grid(padx=10, pady=5, row=2, column=0, sticky="w")
backing_mode_menu.grid(padx=10, pady=5, row=2, column=1)
backing_model_label.grid(padx=10, pady=5, row=3, column=0, sticky="w")
backing_model_menu.grid(padx=10, pady=5, row=3, column=1)
singers_label.grid(padx=10, pady=5, row=4, column=0, sticky="w")
singers_menu.grid(padx=10, pady=5, row=4, column=1)
on_singers_change()  # singer rows 1-4 go in rows 5-8 when shown
dereverb_checkbox.grid(padx=10, pady=5, row=9, column=0, columnspan=2, sticky="w")
restore_reverb_checkbox.grid(padx=10, pady=5, row=10, column=0, columnspan=2, sticky="w")
dereverb_backing_checkbox.grid(padx=10, pady=5, row=11, column=0, columnspan=2, sticky="w")
save_stems_checkbox.grid(padx=10, pady=5, row=12, column=0, columnspan=2, sticky="w")
learn_header.grid(padx=10, pady=(20, 5), row=13, column=0, columnspan=2, sticky="w")
learn_mode_label.grid(padx=10, pady=5, row=14, column=0, sticky="w")
learn_mode_menu.grid(padx=10, pady=5, row=14, column=1)
rate_last_button.grid(padx=10, pady=5, row=15, column=0)
rate_other_button.grid(padx=10, pady=5, row=15, column=1)
learn_status_label.grid(padx=10, pady=5, row=16, column=0, columnspan=2, sticky="w")
update_learn_status()

apply_quality_mode(max_quality_var.get())  # set precision before any model is loaded

# Let the window size itself to fit all widgets (a fixed size cut off the right panel
# on some display-scaling settings). It still grows when the output panel appears.
root.update_idletasks()
tk.Tk.geometry(root, "")

root.mainloop()
