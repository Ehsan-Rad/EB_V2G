import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import rainflow

from V2G import ParamProcess


class ResultAnalyzer:
    def __init__(self, result_name="Solution"):
        self.A = ParamProcess()
        self.result_name = result_name
        self._load_results()
        self._extract_variables()

    def _load_results(self):
        with open(f"Output Data/{self.result_name}.pkl", "rb") as f:
            self.solution = pickle.load(f)

    def _extract_variables(self):
        A = self.A
        
        self.x = np.zeros((len(A.CType),len(A.BNum), len(A.TSlot)))
        self.pch = np.zeros((len(A.BNum), len(A.TSlot)))
        self.pdch = np.zeros((len(A.BNum), len(A.TSlot)))
        self.e = np.zeros((len(A.BNum), len(A.TSlot)))
        self.soc = np.zeros((len(A.BNum), len(A.TSlot)))
        self.ISOC = np.zeros(len(A.BNum))
        self.cap = np.zeros(len(A.BNum))
        self.Objective = self.solution.get(f"Objective", 0)

        for k in A.BNum:
            self.ISOC[k] = self.solution.get(f"ISOC[{k}]", 0)
            self.cap[k] = self.solution.get(f"cap[{k}]")
            for t in A.TSlot:
                self.pch[k, t] = self.solution.get(f"pch[{k},{t}]", 0)
                self.pdch[k, t] = self.solution.get(f"pdch[{k},{t}]", 0)
                self.e[k, t] = self.solution.get(f"e[{k},{t}]", 0)
                self.soc[k, t] = self.e[k, t]/self.cap[k]
                for idx, i in enumerate(A.CType):
                    self.x[idx,k,t] = self.solution.get(f"x[{i},{k},{t}]", 0)  
        
    def count_cycles(self, vehicles=None):
        """
        Apply rainflow cycle counting on the SOC profile of each vehicle. 
        Returns a DataFrame with cycle counts and DoD per vehicle and prints a summary.
        """
        A = self.A
        vehicles = vehicles if vehicles is not None else list(A.BNum)
        results = []
        for k in vehicles:
            soc_profile = self.soc[k, :]

            for rng, count in rainflow.count_cycles(soc_profile):
                results.append({
                    "Vehicle": k,
                    "DoD (%)": rng * 100,
                    "Count":   count,
                })

        df = pd.DataFrame(results)
        #------------------------Print Summary-------------------------------------------------
        # print("\n--- Rainflow Cycle Counting Summary ---")
        # for k in vehicles:
        #     vdf = df[df["Vehicle"] == k]
        #     total_cycles = vdf["Count"].sum()
        #     avg_dod = (vdf["DoD (%)"] * vdf["Count"]).sum() / total_cycles if total_cycles > 0 else 0
        #     print(f"Vehicle {k}: {total_cycles:.1f} total cycles | Avg DoD: {avg_dod:.2f}%")

        # path = f"Output Data/{self.result_name}_cycles.xlsx"
        # df.to_excel(path, index=False, sheet_name="Rainflow Cycles")
        # print(f"Saved cycle data to: {path}")

        return df
    
    
    def calculate_degradation_costs(self, vehicles=None, battery_cost_per_kwh=600):
        """
        Calculate battery degradation costs for each vehicle using rainflow cycle
        counts and the empirical cycle-life model (deg_est).

        Degradation cost per cycling event:
            cost = (battery_replacement_cost / N_life) * count

        where N_life = Deg_Est(CR, DoD) is the cycle life at the given conditions.

        Args:
            vehicles:             List of vehicle IDs to process (default: all).
            battery_cost_per_kwh: Battery cost in $/kWh.

        Returns:
            df_cost: DataFrame with columns:
                    [Vehicle, DoD (%), C-Rate, Cycles to Failure, Count, 
                    Cost per Cycle ($), Total Cost ($)]
            summary: Series with total degradation cost per vehicle.
        """

        def Deg_Est(CR, DOD):
            """
            Estimate cycle life (cycles to failure) given C-Rate and Depth of Discharge.
            Args:
                CR:  C-Rate (charging power / battery capacity)
                DOD: Depth of Discharge as a fraction (0 to 1)
            
            Returns:
                N_life: Estimated number of cycles to failure
            """
            if CR < 0.2:
                C1 = 4
            else:
                C1 = 1.041 * (CR ** (-0.445))

            if DOD < 0.05:
                C2 = 40000
            else:
                C2 = 946.1 * (DOD ** (-1.079))
            
            return C1 * C2


        A = self.A
        vehicles = vehicles if vehicles is not None else list(A.BNum)

        results = []

        for k in vehicles:
            # --- Battery parameters for this vehicle ---
            battery_capacity_kwh = self.cap[k]  
            battery_cost = battery_capacity_kwh * battery_cost_per_kwh 

            # --- C-Rate: use mean absolute power (charging + discharging) ---
            total_power    = self.pch[k, :]+ self.pdch[k, :]  
            mean_power = total_power.mean() if len(total_power) > 0 else 0.0
            CR = mean_power / battery_capacity_kwh 

            # --- Rainflow cycle counts ---
            soc_profile = self.soc[k, :]
            for rng, count in rainflow.count_cycles(soc_profile):
                DoD = rng  
                N_life = Deg_Est(CR, DoD)
                if N_life is None:
                    raise ValueError(f"Deg_Est returned None for CR={CR:.4f}, DoD={DoD:.4f}")

                if N_life > 0 and DoD > 0:
                    cost_per_cycle = battery_cost / N_life
                    total_cost = cost_per_cycle * count
                else:
                    cost_per_cycle = 0.0
                    total_cost = 0.0

                results.append({
                    "Vehicle":              k,
                    "DoD (%)":             DoD * 100,
                    "C-Rate":              round(CR, 4),
                    "Cycles to Failure":   round(N_life, 1),
                    "Count":               count,
                    "Cost per Cycle ($)":  round(cost_per_cycle, 6),
                    "Total Cost ($)":      round(total_cost, 4),
                })

        df_cost = pd.DataFrame(results)


        # Summary: total degradation cost per vehicle
        summary = (
            df_cost.groupby("Vehicle")["Total Cost ($)"]
            .sum()
            .rename("Total Degradation Cost ($)")
        )

        print("\n=== Battery Degradation Cost Summary ===")
        # print(summary.to_string())
        print(f"Fleet Objective: {self.Objective:,.2f}")
        print(f"\nFleet Total Cycling: ${summary.sum():,.2f}")

        return df_cost, summary

    
    def export_to_excel(self):
        """Export optimization results to a single Excel file."""
        A = self.A

        path = f"Output Data/{self.result_name}_results.xlsx"
        with pd.ExcelWriter(path, engine="openpyxl") as writer:

            # pch, pdch, e: shape (vehicles x timeslots)
            for matrix, sheet_name in [(self.pch, "Charging Power (pch)"), 
                                        (self.pdch, "Discharging Power (pdch)"), 
                                        (self.e, "State of Charge (e)")]:
                df = pd.DataFrame(
                    matrix,
                    index=pd.Index(A.BNum, name="Vehicle"),
                    columns=pd.Index(A.TSlot, name="TimeSlot")
                )
                df.to_excel(writer, sheet_name=sheet_name)

            # ISOC: per vehicle only, no time dimension
            df_isoc = pd.DataFrame(
                {"ISOC": self.ISOC},
                index=pd.Index(A.BNum, name="Vehicle")
            )
            df_isoc.to_excel(writer, sheet_name="Initial SOC (ISOC)")
            df_cycles = self.count_cycles()
            df_cycles.to_excel(writer, sheet_name="Rainflow Cycles", index=False)

        print(f"Saved all variables to: {path}")

    def plot_soc(self, vehicles=None):
        """Plot SOC (energy) over time for selected vehicles."""
        A = self.A
        vehicles = vehicles if vehicles is not None else list(A.BNum)

        fig, ax = plt.subplots(figsize=(12, 5))
        for k in vehicles:
            ax.plot(self.e[k, :], label=f"Vehicle {k}")
        ax.set_xlabel("Time Slot (15-min intervals)")
        ax.set_ylabel("Energy (kWh)")
        ax.set_title("State of Charge Over Time")
        ax.legend(loc="upper right", fontsize=7)
        plt.tight_layout()
        # plt.savefig(f"Output Data/{self.result_name}_SOC.png", dpi=150)
        plt.show()

    def plot_fleet_power(self):
        """Plot aggregated charging and discharging power over time."""
        total_pch = self.pch.sum(axis=0)
        total_pdch = self.pdch.sum(axis=0)
        net = total_pch - total_pdch

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(total_pch, label="Total Charging (kW)", color="green")
        ax.plot(total_pdch, label="Total Discharging (kW)", color="red")
        ax.plot(net, label="Net Power (kW)", color="blue", linestyle="--")
        ax.set_xlabel("Time Slot (15-min intervals)")
        ax.set_ylabel("Power (kW)")
        ax.set_title("Fleet Aggregate Power")
        ax.legend()
        plt.tight_layout()
        # plt.savefig(f"Output Data/{self.result_name}_Power.png", dpi=150)
        plt.show()

    def plot_rate_vs_power(self):
        """Overlay electricity rate with net fleet power to sanity check optimization."""
        A = self.A
        net = self.pch.sum(axis=0) - self.pdch.sum(axis=0)

        fig, ax1 = plt.subplots(figsize=(12, 5))
        ax1.plot(net, color="blue", label="Net Power (kW)")
        ax1.set_xlabel("Time Slot (15-min intervals)")
        ax1.set_ylabel("Net Power (kW)", color="blue")

        ax2 = ax1.twinx()
        ax2.plot(A.Rate, color="orange", linestyle="--", label="Rate ($/kWh)")
        ax2.set_ylabel("Rate ($/kWh)", color="orange")

        ax1.set_title("Rate vs Net Fleet Power")
        fig.legend(loc="upper right", bbox_to_anchor=(1, 1), bbox_transform=ax1.transAxes)
        plt.tight_layout()
        # plt.savefig(f"Output Data/{self.result_name}_RateVsPower.png", dpi=150)
        plt.show()


RA = ResultAnalyzer("V2G_Jan14")
RA.calculate_degradation_costs()
RA.export_to_excel()
# RA.plot_soc(vehicles=[0])
# RA.plot_fleet_power()
# RA.plot_rate_vs_power()

RA2 = ResultAnalyzer("ChargeOnly_Jan14")
RA2.calculate_degradation_costs()
RA2.export_to_excel()