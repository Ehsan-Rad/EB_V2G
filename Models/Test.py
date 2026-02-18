def __init__(self, *CHPairs):
        env = gp.Env(empty=True)
        env.setParam('WLSACCESSID', 'cf47de76-4a22-4158-a152-e400a3a07381')
        env.setParam('WLSSECRET', '0f3b4536-9c64-456f-a918-efcd22082d00')
        env.setParam('LICENSEID', 2542088)
        env.start()
        self.model = gp.Model("Electric Vehicle Scheduling Problem", env=env)
        self.build_model(*CHPairs)
        # self.model.write("model.lp")
    
    def build_model(self, CHPairs):

        # Inputs 
        Network = Trip.Network()
        RT, RR, RC, DT = Network.routes(CHPairs) 
        IR = Network.incompatible(RT,DT)
        theta, deadhead = Network.Energy_cal(RT, RR)
        phi, energy = Network.Charge_cal(RT, RR, 50)
        LT = range(len(RT))
        LT0 = range(len(RT)+2)
        LT01 = range(len(RT)+1)
        LR = range(len(RR))
        LR0 = range(len(RR)+2)
        LC = range(len(RR), len(LT0)-2)
        Sink = len(RT)+1
        Source = len(RT)
        total_charger = sum(pair[0] for pair in CHPairs)
        self.total_charger = total_charger
        batch_size = len(LC)//total_charger # to identify the arcs associated with each charger 
        batches = [ LC[b * batch_size : (b+1) * batch_size]
                    for b in range(total_charger)
                  ]   

        self.LT, self.LT0, self.LR, self.LC, self.Source = LT, LT0, LR, LC, Source

        # Specifications
        CV = 1100000/(365*18)
        CC = 35000/(365*12)
        elec = 0.15

        # Variables
        x = self.model.addVars(LT0, LT0, vtype=GRB.BINARY, name="x")
        y = self.model.addVars(total_charger, vtype=GRB.BINARY, name="y")
        e = self.model.addVars(LT0, vtype=GRB.CONTINUOUS, name="e")
        # p = self.model.addVars(LT0, lb = 0, ub = 1, vtype=GRB.CONTINUOUS, name="p")

        # Constraints 
        # 1. Service coverage
        for i in LR:
            self.model.addConstr(gp.quicksum(x[i, j] for j in LT0) == 1) 

        for j in LR:
            self.model.addConstr(gp.quicksum(x[i, j] for i in LT0) == 1) 

        # 1. Limiting Charge arcs
        for i in LC:
            self.model.addConstr(gp.quicksum(x[i, j] for j in LT0) <= 1) 
        for j in LC:
            self.model.addConstr(gp.quicksum(x[i, j] for i in LT0) <= 1) 

        # Charger usuage
        for b in range(total_charger):
            batch_indices = batches[b]
            for k in batch_indices:
                self.model.addConstr( gp.quicksum(x[i, k] for i in LT0) <= y[b])
        
        # Symmetry of mirroring charging arcs 
        for b in range(total_charger):
            for k in batches[b]:
                if RT[k,0] < 0:
                    self.model.addConstrs(x[k, i] == x[k+8, i] for i in LT0)
                    self.model.addConstrs(x[i, k] == x[i, k+8] for i in LT0)

        # 2. Flow conservation
        for j in LT:
            self.model.addConstr(gp.quicksum(x[i, j] for i in LT0) - gp.quicksum(x[j,h] for h in LT0) == 0) 
            #VSP.addConstr( gp.quicksum(x[i, j] for i in LT0) <= 1 ) 


        # 3. Sink and Source
        self.model.addConstr(gp.quicksum(x[i,len(RT)] for i in LT0) == 0)
        self.model.addConstr(gp.quicksum(x[len(RT)+1,i] for i in LT0) == 0)
        self.model.addConstr(gp.quicksum(x[len(RT), i] for i in LT0) == gp.quicksum(x[i, len(RT)+1] for i in LT0))


        # 4. Conflict 
        for (i,j) in IR:
            self.model.addConstr(x[i,j] == 0)

        # 5. Additional 
        for i in LT0:
            self.model.addConstr( x[i, i] == 0 ) 
            for j in LT0:
                self.model.addConstr( x[i, j] + x[j, i] <= 1)



        # 6. Energy Constraints  
        # for j in LT: 
        #     VSP.addConstr( e[j] ==  gp.quicksum(w[i,j] for i in LT0)  
        #                  - gp.quicksum(theta[i,j]*x[i,j] for i in LT0) 
        #                  + gp.quicksum(phi[i,j]*x[i,j] for i in LT)
        #                  )
        for j in LT: 
            self.model.addConstr( e[j] ==  gp.quicksum(e[i]*x[i,j] for i in LT0)  
                        - gp.quicksum(theta[i,j]*x[i,j] for i in LT0) 
                        + gp.quicksum(phi[i,j]*x[i,j] for i in LT0)
                        )
            self.model.addConstr( e[j] <= gp.quicksum(x[i,j] for i in LT0)*360 )
            self.model.addConstr( e[j] >= gp.quicksum(x[i,j] for i in LT0)*40 )
         # 7. Ensuring that the connecting node to the Sink node has enough energy to deadhead back to the depot
            self.model.addConstr( e[j] >= x[j, Sink]*(150 + theta[j, Sink]) )
         # Making sure charging fraction is symetery-breakingly constrained by connecting arcs
            # self.model.addConstr( p[j] <=  gp.quicksum(phi[i,j]*x[i,j] for i in LT0))


        # 7. Source and Sink node constraints
        self.model.addConstr( e[Source] == 150 ) 
        self.model.addConstr( e[Sink] ==  gp.quicksum(e[i]*x[i,Sink] for i in LT0)  
                              - gp.quicksum(theta[i,Sink]*x[i,Sink] for i in LT0) 
                              + gp.quicksum(phi[i,Sink]*x[i,Sink] for i in LT)
                            )

        # self.model.addConstr( e[Sink] <= gp.quicksum(x[i,Sink] for i in LT0)*280 )
        # self.model.addConstr( e[Sink] >= gp.quicksum(x[i,Sink] for i in LT0)*140 )

        # for i in LT01:
        #     for j in LT0:
        #             VSP.addConstr( w[i,j] >=  35*x[i,j])
        #             VSP.addConstr( w[i,j] <=  280*x[i,j])
        #             VSP.addConstr( w[i,j] >= e[i] - 280 - (280*x[i,j]))
        #             VSP.addConstr( w[i,j] <=  e[i] - 35 - (35*x[i,j]))

        # for j in LT01:
        #         VSP.addConstr( w[len(RT)+1,j] == 0)


        # Objective 
        self.model.setObjective( CV*gp.quicksum(x[len(RT), i] for i in LT) 
                        + gp.quicksum(elec*1.05*deadhead[i,j]*x[i, j] for i in LT0 for j in LT0)  
                        + gp.quicksum(elec*energy[i,j]*x[i, j] for i in LT0 for j in LC)
                        + CC*gp.quicksum(y[b] for b in range(total_charger)), 
                        GRB.MINIMIZE
                        )
        # self.model.setObjective( gp.quicksum(x[len(RT), i] for i in LT0),
        #                 GRB.MINIMIZE
        #                 )
        
        # Commit all the changes
        self.model.update()
        self.x, self.e, self.y = x, e, y # store variables for external use
        self.model.Params.LogFile = "EVSP.log"
        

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