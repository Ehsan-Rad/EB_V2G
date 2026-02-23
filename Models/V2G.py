import numpy as np
import pandas as pd
import gurobipy as gp
from gurobipy import GRB
import json
import pickle
import matplotlib.pyplot as plt

class ParamProcess:
    def __init__(self, file_path="Input Data/Alpha.xlsx", epsilon=1.05):
        self.Sheet = pd.read_excel(file_path, sheet_name="15-Min Alpha").to_numpy()
        self.epsilon = epsilon
        self.blocks = range(1,len(self.Sheet))
        
        self.Alpha_Prime = np.zeros((len(self.blocks), 96))
        self.Mileage = np.zeros(len(self.blocks))
        self.D = np.zeros(len(self.blocks))
        
        self._compute_alpha()
        self._compute_param(Ch_power = [50, 75], Time_steps = 96) 
        self._compute_rate(dir = "Input Data/Price_Jan2025.csv", d=14)
    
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
         # Chargers power should be inputed as a list as CPo = [50, 75] in kW
        self.CType = [str(i)+ ' kW' for i in Ch_power] 
        self.Power = dict(zip(self.CType, Ch_power))
        self.BNum = range(len(self.blocks))
        self.TSlot = range(Time_steps)
        self.etha = 0.95
        self.BCInc = range(8) #Battery capacity incerements
        self.DCost = 0.6355  # $/kW/Day
    
    def _compute_rate(self, dir = "Input Data/Price_Jan2025.csv", d=14):

        Pr = np.genfromtxt(dir, delimiter=',', skip_header=1)
        self.PDay = d

        start = 1 + 287 * d
        self.Rate = Pr[start:start+288:3, 3] / 1000 + 0.15

class fleet_scheduler:
    def __init__(self, V2G=True):

        # importing the license from a json file 
        with open("/Users/ekhe0002/Repository/V2G/Gurobi_License.json") as f:
            Gurobilicense = json.load(f)
        self.env = gp.Env(empty=True)
        self.env.setParam('WLSACCESSID', Gurobilicense["WLSACCESSID"])
        self.env.setParam('WLSSECRET', Gurobilicense["WLSSECRET"])
        self.env.setParam('LICENSEID', int(Gurobilicense["LICENSEID"]))
        self.env.start()
        # Building the other model 
        self.V2G = V2G
        self.model = gp.Model("Electric Fleet Scheduling", env=self.env)
        self.build_model()
    
    def _import_solution(self, dir = "Input Data/Baseline.pkl"):
        A = ParamProcess()

        with open(dir, 'rb') as f:
            S = pickle.load(f)
        
        y = np.zeros((len(A.BNum), len(A.BCInc)))
        z = {}

        for k in A.BNum:
            for j in A.BCInc:
                if S.get(f"y[{k},{j}]") == None:
                    continue
                else:
                    y[k, j] = S.get(f"y[{k},{j}]")

        self.cap = {k:y[k, :].sum()*50 + 250 for k in A.BNum}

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
        pch = self.model.addVars(A.BNum, A.TSlot, lb=0, vtype=GRB.CONTINUOUS, name="pch")
        pdch = self.model.addVars(A.BNum, A.TSlot, lb=0, vtype=GRB.CONTINUOUS, name="pdch")
        e = self.model.addVars(A.BNum, A.TSlot, lb=25, vtype=GRB.CONTINUOUS, name="e")
        d = self.model.addVar(lb=0, vtype=GRB.CONTINUOUS, name="d")
        ISOC = self.model.addVars(A.BNum, lb=25, vtype=GRB.CONTINUOUS, name="ISOC")

    # --- Charge-only baseline: fix pdch to zero ---
        if not self.V2G:
            self.model.addConstrs(
                (pdch[k, t] == 0 for k in A.BNum for t in A.TSlot),
                name="no_v2g"
            )
    
        # Constraints 

        # Charger avaliablity constraints 
        self.model.addConstrs(
            (gp.quicksum(x[i, k, t] for k in A.BNum) <= z[i] 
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
            (pch[k,t] <= gp.quicksum(A.Power[i] * x[i, k, t] for i in A.CType)
            for k in A.BNum for t in A.TSlot), 
            name="Charging"
        )

        self.model.addConstrs(
            (pdch[k, t] <= gp.quicksum(A.Power[i] * x[i, k, t]  for i in A.CType)
            for k in A.BNum for t in A.TSlot),
            name="Discharging"
        )

        # Energy lower bound
        self.model.addConstrs(
            (25 + 5 * y[k, :].sum() <= e[k, t]
            for t in A.TSlot for k in A.BNum),
            name="energy_lb"
        )

        # Energy upper bound
        self.model.addConstrs(
            (e[k, t] <= 200 + (40 * y[k, :].sum())
            for t in A.TSlot for k in A.BNum),
            name="energy_ub"
        )

        # Energy Balance and cyclablity
        for t in A.TSlot:
            for k in A.BNum:
                if t == 0:
                    self.model.addConstr(e[k, t] == ISOC[k] + (A.etha * pch[k, 95])/4 - ((1/A.etha)*pdch[k, 95])/4
                                - (1 - A.Alpha2[k, t]) * (A.D[k] + (A.D[k] * y[k, :].sum() * 0.01)), 
                                name = "energy balance")
                                
                    for i in A.CType:
                        self.model.addConstr(x[i, k, t] - x[i, k, 95] <= 1 - gp.quicksum(x[i, k, 95] for i in A.CType), 
                        name = "unswitching"
                        )
                else:
                    self.model.addConstr(e[k, t] == e[k, t-1] + (A.etha * pch[k, t-1])/4 - ((1/A.etha)*pdch[k, t-1])/4
                    - (1-A.Alpha2[k, t])*(A.D[k]+ (A.D[k]* y[k, :].sum() * 0.01)), name = "energy balance") 
                    for i in A.CType:
                        self.model.addConstr(x[i, k, t] - x[i, k, t-1] <= 1 - gp.quicksum(x[i, k, t-1] for i in A.CType), 
                        name = "unswitching")

                if t == 95:
                    self.model.addConstr(e[k, t] >= ISOC[k], name="cyclablity")
                        
        self.model.setObjective( gp.quicksum((pch[k,t]*A.Rate[t]/4) - (pdch[k,t]*A.Rate[t]/4) for k in A.BNum for t in A.TSlot)
            + (A.DCost*d), GRB.MINIMIZE)
    

    def optimize(self, TL, SimName="Solution"):

        self.model.Params.Logfile = f"Output Data/{SimName}.log"
        self.model.setParam('Heuristics', 1)
        self.model.setParam('Timelimit', TL)
        # self.model.setParam('MIPGap', 0.01)
        self.model.optimize()

        if self.model.SolCount == 0:
            print("No solution found.")
            return None, None

        A = ParamProcess()
        y, z = self._import_solution()

        # Retrieve decision variables
        x = self.model.getVarByName
        results = {}

        # Save all variable values into a flat dict (same format as Baseline.pkl)
        solution = {}
        for v in self.model.getVars():
            solution[v.VarName] = v.X
        
        solution.update({'Objective': self.model.ObjVal, 'Best Bound': self.model.ObjBound, 
                        'Runtime': self.model.Runtime}
                        )
    
        for k, v in self.cap.items():
            solution[f"cap[{k}]"] = v
        # Save to pickle
        with open(f"Output Data/{SimName}.pkl", "wb") as f:
            pickle.dump(solution, f)

        print(f"Objective: {self.model.ObjVal:.4f}")
        print(f"MIP Gap:   {self.model.MIPGap*100:.2f}%")
        print(f"Runtime:   {self.model.Runtime:.1f}s")

        return solution, self.model.ObjVal


if __name__ == "__main__":
    FS_v2g = fleet_scheduler(V2G=True)
    FS_v2g.optimize(TL=300, SimName="V2G_Jan14")

    FS_co = fleet_scheduler(V2G=False)
    FS_co.optimize(TL=300, SimName="ChargeOnly_Jan14")