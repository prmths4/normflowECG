import pandas as pd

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
            last_exp = int(df["ExperimentNumber"].max())
            # this is to guarantee compatibility with the old file
            self.logged_configs = [el for el in list(df.columns) if "." in el]
            lc = [x for x in self.logged_configs if x != "out.ExperimentNotes"]
            print(lc)
            # logged_values.remove(logged_values)
            # print(logged_values)
            self.experiment_number = last_exp + 1
            values = [
                type(df.iloc[0][colname])(self.config.get(*colname.split(".")))
                for colname in lc
            ]
            # print(df[logged_values])
            # print(df[logged_values].isin(values).all(axis=1))
            if self.skip_dup and df[lc].isin(values).all(axis=1).any():
                print("duplicate experiment")
                raise DuplicateException
            #self.logged_configs = ['out.ExperimentNotes'] + self.logged_configs


        except (FileNotFoundError, pd.errors.EmptyDataError, IndexError):
            self.experiment_number = 0
            #print(logged_values)
            self.logged_configs = (
                ["out.ExperimentNotes","data.SampleFrequency", "data.ECGClass"]
                + [
                    section + "." + key
                    for section in ["preprocessing", "train", "flow"]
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