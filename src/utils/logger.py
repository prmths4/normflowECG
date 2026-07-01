import pandas as pd
import numpy as np

class DuplicateException(Exception):
    pass

class Logger():
    def __init__(self,config,logged_values=[]):
        self.config = config
        self.out_path = self.config.get("out","OutputDirectory")
        self.log_file = self.config.get('out','LogFile')
        self.skip_dup = self.config.getboolean('out', 'SkipDuplicates')
        self.experiment_number = 0
        self.expected_arg_number = len(logged_values)
        self.logged_configs = []
        try:
            df = pd.read_csv(open(self.out_path + self.log_file, "r"))
            df = df.fillna('')
            if(len(df)>0):
                last_exp = int(df["ExperimentNumber"].max())
            else:
                last_exp = -1
            # this is to guarantee compatibility with the old file
            self.logged_configs = [el for el in list(df.columns) if "." in el]
            lc = [x for x in self.logged_configs if x != "out.ExperimentNotes"]

            self.experiment_number = last_exp + 1
            values = [
                type(df.iloc[0][colname])(self.config.get(*colname.split("."))) 
                if not isinstance(np.bool(True),type(df.iloc[0][colname]))
                else np.bool(self.config.getboolean(*colname.split('.')))
                for colname in lc 
            ]
            #print('value from self.config.get'self.config.get('flow','trainablebasedistribution'))
            #print('value from df',df[df['ExperimentNumber']==8]['flow.trainablebasedistribution'])
            #print(values)

            #print(df[df['ExperimentNumber']==8][lc].eq(values).sum())
            #print(df[logged_values].isin(values).all(axis=1).sum())
            match = df[lc].eq(values).all(axis=1).any()
            if self.skip_dup and match:    
                raise DuplicateException
            #self.logged_configs = ['out.ExperimentNotes'] + self.logged_configs


        except (FileNotFoundError, pd.errors.EmptyDataError, IndexError):
            self.experiment_number = 0
            #print(logged_values)
            self.logged_configs = (
                ["out.ExperimentNotes","data.SampleFrequency", "data.ECGClass"]
                + [
                    section + "." + key
                    for section in ["preprocessing", "train", "flow","finetune"]
                    for key in self.config[section]
                ])
            #print(self.logged_configs)
            df = pd.DataFrame(columns=['ExperimentNumber']+self.logged_configs+logged_values)
            df.to_csv(self.out_path+self.log_file, index=False)


    def log(self, logged_values): #NOTES, best_train_loss, final_train_loss, best_val)
        #with open(self.out_path + self.log_file, "r") as logfile:
        #    df = pd.read_csv(logfile)
        if(len(logged_values) != self.expected_arg_number):
            raise TypeError(f'log() takes {self.expected_arg_number} values ({len(logged_values)} given)')
        row = (
            [str(self.experiment_number)]
            + [self.config.get(*(colname.split("."))) for colname in self.logged_configs]
            + [str(x) for x in logged_values]
        )
        row = ','.join(row)
        if self.experiment_number != 0:
            row = '\n'+row
        with open(self.out_path+self.log_file, 'a') as logfile:
            logfile.write(row)
        #df.to_csv(self.out_path+self.log_file, index=False)