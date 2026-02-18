import numpy as np
import pandas as pd
import gurobipy as gp
from gurobipy import GRB
import json
import pickle

class ParamProcess:
    def __init__(self, file_path="Input Data/Alpha.xlsx", epsilon=1.05):
        self.Sheet = pd.read_excel(file_path, sheet_name="15-Min Alpha").to_numpy()
        self.epsilon = epsilon
        self.blocks = range(len(self.Sheet))
        
        self.Alpha_Prime = np.zeros((len(self.blocks), 96))
        self.Mileage = np.zeros(len(self.blocks))
        self.D = np.zeros(len(self.blocks))
        
        self._compute_alpha()
        self._compute_param(Ch_power = [50, 75], Time_steps = 96) 
        self._compute_rate()
    
    def _compute_alpha(self):
        N = self.blocks
        for i in N:
            self.Alpha_Prime[N.index(i)] = self.Sheet[i, 1:97]
            self.Mileage[N.index(i)] = self.Sheet[i, 98]

        self.Alpha = self.Alpha_Prime.copy()
        for i in N:
            self.D[N.index(i)] = (self.Mileage[N.index(i)] * self.epsilon) / np.count_nonzero(self.Alpha_Prime[N.index(i)] == 0)

        self.Alpha[self.Alpha < 0] = 0
        self.Alpha2 = np.abs(self.Alpha_Prime)
    
    def _compute_param(self, Ch_power=[50, 75], Time_steps = 96):
        self.Power = Ch_power # Chargers power should be inputed as a list as CPo = [50, 75] in kW
        self.CType = [str(i)+ ' kW' for i in Ch_power] 
        self.BNum = range(len(self.blocks))
        self.TSlot = range(Time_steps)
        self.etha = 0.95
        self.BCInc = range(8) #Battery capacity incerements
        self.DCost = 0.6355  # $/kW/Day
    
    def _compute_rate(self, dir = "V2G/Input Data/Price_Jan2025.csv", d=14):

        Pr = np.genfromtxt(dir, delimiter=',', skip_header=1)
        self.PDay = d
        Rate = []
        for j in range(1+(287*d), 289 + (286*d), 3):
            Rate.append(Pr[j, 3])
        Rate = Rate/1000
        self.Rate = [a + 0.15 for a in Rate]        

class fleet_scheduler:
    def __init__(self):

        # importing the license from a json file 
        with open("/Users/ekhe0002/Repository/V2G/Gurobi_License.json") as f:
            Gurobilicense = json.load(f)
        self.env = gp.Env(empty=True)
        self.env.setParam('WLSACCESSID', Gurobilicense["WLSACCESSID"])
        self.env.setParam('WLSSECRET', Gurobilicense["WLSSECRET"])
        self.env.setParam('LICENSEID', int(Gurobilicense["LICENSEID"]))
        self.env.start()
        # Building the other model 
        self.model = gp.Model("Electric Fleet Scheduling", env=self.env)
        self.build_model()
    
    def _import_solution(self, dir = "V2G/Input Data/Baseline.pkl"):
        A = ParamProcess()

        with open(dir, 'rb') as f:
            S = pickle.load(f)
        
        y = np.zeros(A.Bnum, A.BCInc)
        z = np.zeros(A.CType)

        for k in A.BNum:
            for j in range(8):
                if S.get(f"y[{k},{j}]") == None:
                    continue
                else:
                    y[k, j] = + S.get(f"y[{k},{j}]")

        for i in A.CType:
            if S.get(f"z[{i}]") == None:
                z[i] = 0
            else:
                z[i] = S.get(f"z[{i}]")
        return y, z
        

    def build_model(self):
        # importing the required data 
        A = ParamProcess()
        y, z = self._import_solution()

        # Variables
        x = self.model.addVars(A.CType, A.BNum, A.TSlot, vtype=GRB.BINARY, name="x")
        pch = self.model.addVars(A.BNum, A.TSlot, lb=0, vtype=GRB.CONTINUOUS, name="p_ch")
        pdch = self.model.addVars(A.BNum, A.TSlot, lb=0, vtype=GRB.CONTINUOUS, name="p_dch")
        e = self.model.addVars(A.BNum, A.TSlot, lb=25, vtype=GRB.CONTINUOUS, name="e")
        d = self.model.addVar(lb=0, vtype=GRB.CONTINUOUS, name="d")
        ISOC = self.model.addVars(A.BNum, lb=25, vtype=GRB.CONTINUOUS, name="ISOC")


        # Constraints 

        # Charger avaliablity constraints 
        self.model.addConstrs(
            (z[i] >= gp.quicksum(x[i, k, t] for k in A.BNum)
            for i in A.CType for t in A.TSlot),  name="charger_availablity"
        )
        
        # Charging station power limit 
        self.model.addConstrs(
            (pch.sum('*',t) - pdch.sum('*', t) <= d for t in A.TSlot),
            name="power_limit"
        )

        # Charger assignment 
        self.model.addConstrs(
            (x.sum('*', k, t) <= A.Alpha[k, t]
            for t in A.TSlot for k in A.BNum),
            name="charger_assignment"
        )

        # Charge/Discharge
        self.model.addConstrs(
            (pch[k,t] <= A.Power*x.sum('*',k,t) for k in A.BNum for t in A.TSlot),
            name="charge_action"
        )
        self.model.addConstrs(
            (pdch[k,t] <= A.Power*x.sum('*',k,t) for k in A.BNum for t in A.TSlot),
            name="discharge_action"
        )

        # Energy lower bound
        self.model.addConstrs(
            (25 + 5 * y.sum(k, '*') <= e[k, t]
            for t in A.TSlot for k in A.BNum),
            name="energy_lb"
        )

        # Energy upper bound
        self.model.addConstrs(
            (e[k, t] <= 200 + 40 * y.sum(k, '*')
            for t in A.TSlot for k in A.BNum),
            name="energy_ub"
        )

        #
        for t in A.TSlot:
            for k in A.BNum:
                        if t == 0:
                            self.model.addConstr(e[k, t] == ISOC[k] + (A.etha * pch[k, 95] / 4) - ((1/A.etha)*pdch[k, 95] / 4)
                                        - (1 - A.Alpha2[k, t]) * (A.D[k] + gp.quicksum((A.D[k] * y[k, j] * 0.01) for j in A.BCInc)), 
                                        name = "energy balance")
                                        
                            for i in A.CType:
                                self.model.addConstr(x[i, k, t] - x[i, k, 95] <= 1 - gp.quicksum(x[i, k, 95] for i in A.CType), 
                                name = "unswitching"
                                )
                        else:
                            self.model.addConstr(e[k, t] == e[k, t-1] + (A.etha * pch[k, t-1] / 4) - ((1/A.etha)*pdch[k, t-1] / 4) 
                            - (1-A.Alpha2[k, t])*(A.D[k]+gp.quicksum((A.D[k]*y[k, j] * 0.01) for j in A.BCInc)), name = "energy balance") 
                            for i in A.CType:
                                self.model.addConstr(x[i, k, t] - x[i, k, t-1] <= 1 - gp.quicksum(x[i, k, t-1] for i in A.CType), 
                                name = "unswitching")

                        if t == 95:
                            self.model.addConstr(e[k, t] >= ISOC[k], name="cyclablity")
                        
                        self.model.setObjective( gp.quicksum((pch[k,t]*A.Rate[t])/4 - (pdch[k,t]*A.Rate[t])/4 for k in A.BNum for t in A.TSlot)
                            + (A.DCost*d), GRB.MINIMIZE)
    

    def optimize(self, TL, logfile=None):
        if logfile:
            self.model.Params.Logfile = logfile
        self.model.setParam('Heuristics', 1)
        self.model.setParam('Timelimit', TL)
        # self.model.setParam('MIPGap', 0.01)
        self.model.optimize()

        return {
        "x": {(i, j): self.x[i, j].X for i in self.LT0 for j in self.LT0},
        "e": {i: self.e[i].X for i in self.LT0},
        "y": {k: self.y[k].X for k in range(self.total_charger)}
        }, self.model.ObjVal


A = ParamProcess()
print(A.Rate)