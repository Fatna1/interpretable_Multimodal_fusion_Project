import modal
import subprocess 
import os

app = modal.App("Multimodal-Fusion")

vol = modal.Volume.from_name("baselines-output", create_if_missing = True)
vol1 = modal.Volume.from_name("splitting_output", create_if_missing = True)

my_image = (
    modal.Image.debian_slim()
    .pip_install("numpy", "pandas", "requests", "matplotlib", "scipy", "h5py","scikit-learn" )
    .add_local_dir(".", remote_path = "/Research_project")
)

# @app.function(image = my_image, gpu = "T4", volumes = {"/outputs": vol})
# def run_baselines_prep():
#     env = {**os.environ, "OUTPUT_DIR": "/outputs"}
#     subprocess.run(["python", "/Research_project/run_baselines_prep.py"], 
#                    cwd = "/Research_project", 
#                    check = True, 
#                    )
#     vol.commit()

@app.function(image = my_image, gpu = "T4", volumes = {"/outputs": vol1})
def fold_splitting():
    env = {**os.environ, "OUTPUT_DIR": "/outputs"}
    subprocess.run(["python", "/Research_project/fold_splitting.py"], 
                   cwd = "/Research_project", 
                   check = True, 
                   env = env,
                   )
    vol1.commit()

@app.function(image = my_image, gpu = "T4")
def train_l2_logistic():
    env = {**os.environ, "OUTPUT_DIR": "/outputs"}
    subprocess.run(["python", "/Research_project/train_l2_logistic.py"], 
                   cwd = "/Research_project", 
                   check = True, 
                   env = env,
                   )
    

@app.local_entrypoint()
def main():
    #run_baselines_prep.remote()
    #fold_splitting.remote()
    train_l2_logistic.remote()
    
        



