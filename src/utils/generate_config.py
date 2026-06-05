# %%
import sys
import pandas as pd
import configparser

def generate_config(logfile,experiment_id,output_file, defaultconfig=None):
    df = pd.read_csv(logfile)
    df.fillna('')
    config = configparser.ConfigParser()
    if(defaultconfig):
        config.read(defaultconfig)
    experiment = df[df['ExperimentNumber']==experiment_id].squeeze()
    if(experiment.empty):
        print(f'Experiment {experiment_id} does not exist')
        return
    for index,value in experiment.items():
        if '.' in index:
            section,item = index.split('.')
            if section not in config.sections():
                config[section] = {}
            config[section][item] = str(value)
    with open(output_file,'w') as of:
        config.write(of)

if __name__ == '__main__':
    if len(sys.argv) == 4:
        logfile = sys.argv[1]
        exp_num = int(sys.argv[2])
        out_file = sys.argv[3]
        generate_config(logfile,exp_num,out_file)
        print(out_file)
    else:
        print('generate_config expects exactly 3 arguments but {len(sys.argv)-1} were given\n correct usage: python generate_config.py <log_file_path> <experiment_id> <out_file_path>')

# %%
