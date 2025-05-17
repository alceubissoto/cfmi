import os
import os.path

mis = 'umis75'
dir = f'./configs/uci/imputation/{mis}'

# num_opt_steps = [
#     25000,
#     5000,
#     500,
#     50
# ]

# subdir = 'train_steps'

# for file in os.listdir(dir):
#     if 'csdi' not in file and 'icfm' not in file:
#         continue
#     if file.endswith('.yaml'):
#         with open(os.path.join(dir, file), 'r') as f:
#             lines = f.readlines()
#         for opt_steps in num_opt_steps:
#             if not os.path.exists(os.path.join(dir, subdir, f'{opt_steps}')):
#                 os.makedirs(os.path.join(dir, subdir, f'{opt_steps}'))
#             with open(os.path.join(dir, subdir, f'{opt_steps}', file), 'w') as f:
#                 for line in lines:
#                     if 'experiment_subdir_base:' in line:
#                         line = line.split(f'{mis}')[0] + f'{mis}/{subdir}/{opt_steps}' + line.split(f'{mis}')[1]
#                     if 'csdi_model_path:' in line:
#                         line = line.split(f'{mis}')[0] + f'{mis}/{subdir}/{opt_steps}' + line.split(f'{mis}')[1]
#                     if 'cfm_model_path:' in line:
#                         line = line.split(f'{mis}')[0] + f'{mis}/{subdir}/{opt_steps}' + line.split(f'{mis}')[1]
#                     f.write(line)

num_opt_steps = [
    5000,
]

subdir = 'train_steps'

for file in os.listdir(dir):
    if 'csdi' not in file and 'icfm' not in file:
        continue
    if file.endswith('.yaml'):
        with open(os.path.join(dir, file), 'r') as f:
            lines = f.readlines()
        for opt_steps in num_opt_steps:
            if not os.path.exists(os.path.join(dir, subdir, f'{opt_steps}')):
                os.makedirs(os.path.join(dir, subdir, f'{opt_steps}'))
            with open(os.path.join(dir, subdir, f'{opt_steps}', file), 'w') as f:
                for line in lines:
                    if 'experiment_subdir_base:' in line:
                        line = line.split(f'{mis}')[0] + f'{mis}/{subdir}/{opt_steps}' + line.split(f'{mis}')[1]
                    if 'csdi_model_path:' in line:
                        line = line.split(f'{mis}')[0] + f'{mis}/{subdir}/{opt_steps}' + line.split(f'{mis}')[1]
                    if 'cfm_model_path:' in line:
                        line = line.split(f'{mis}')[0] + f'{mis}/{subdir}/{opt_steps}' + line.split(f'{mis}')[1]
                    f.write(line)
