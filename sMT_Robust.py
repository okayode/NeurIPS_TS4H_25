 ##########################################################################################################
# load PyTorch


##########################################################################################################
# load libraries
import torch
import torch.nn as nn
import torch.optim as optim
from torchdiffeq import odeint
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import integrate, interpolate
from scipy import optimize
from torch.autograd import grad
from scipy.optimize import curve_fit
from scipy.interpolate import CubicSpline
from scipy.integrate import solve_ivp, odeint
from scipy import interpolate
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler

##########################################################################################################
def compute_row_mean_ignore_nan_and_zero(df):
    """
    Computes the mean of each row in a DataFrame, ignoring NaN and 0 values.
    
    Parameters:
        df (pd.DataFrame): Input DataFrame with numerical data.
    
    Returns:
        pd.DataFrame: A DataFrame with a single column named 'row_mean' containing the computed means.
    """
    # # Replace 0 with NaN to exclude them in mean calculation
    df_no_zero = df.replace(0, np.nan)
    # df_no_zero = df_no_zero.replace(250, np.nan)
    # df_no_zero = df
    
    # Calculate the row-wise mean, skipping NaN
    row_means = df_no_zero.mean(axis=1, skipna=True)
    
    # # Create a DataFrame with the result
    # result = pd.DataFrame({'row_mean': row_means})
    
    return row_means 

##########################################################################################################

# load data
data = pd.read_csv('data/SB+BB Average Graph.csv')
points_lg = np.array([6,9,13,16,20,23])

## Group D GEM-OT-1
data_GEMOT1 = data.loc[0:7]   

## data_GEMOT1 for points_lg
data_GEMOT1_lg = data_GEMOT1.iloc[:,46:61]
data_GEMOT1_lg = data_GEMOT1_lg.drop(['OT-I/GEM'],axis=1)
data_GEMOT1_lg = data_GEMOT1_lg.replace(r'\*', '', regex=True) # Remove '*' from all cells
data_GEMOT1_lg = data_GEMOT1_lg.apply(pd.to_numeric)
sem_GEMOT1_lg = data_GEMOT1_lg.sem(axis=1)
mean_GEMOT1_lg = compute_row_mean_ignore_nan_and_zero(data_GEMOT1_lg)
# print(data_GEMOT1_lg)

gemot_lg = np.asarray(mean_GEMOT1_lg)

##########################################################################################################

# constraining G

t = np.arange(0, 14)
G_0 = 0.5; dG = 1.535
def G(t,G_0,dG):
    t_values = np.array([10,11,12,13,14,15,16,17,18,19,20,21,22,23])
    G_t = G_0*np.exp(-dG*t)
    return t_values, G_t
tt_values, gg_values = G(t,G_0,dG)

# print(gg_values)

tt_intp = np.linspace(10,23,66)
G_intp_fun = interpolate.interp1d(tt_values, gg_values)
G_intp = G_intp_fun(tt_intp)

gg_values_ar = np.concatenate((np.array([0]*20), G_intp))


# interpol point between t=6 and t=23
tt = points_lg
G_vol = gemot_lg
tt_6_23 = np.linspace(6,23,86)
G_6_23 = interpolate.interp1d(tt,G_vol)
G_vol_6_23 = G_6_23(tt_6_23)

new_tt = tt_6_23
new_G_vol2 = G_vol_6_23
# max_data = np.max(new_G_vol2)

# scaler  = MinMaxScaler()
scaler  = RobustScaler()
# scaler  = StandardScaler()
# scaler.fit(new_G_vol2.reshape(-1, 1))
# minmaxdata_1 = scalar.fit_transform(new_G_vol2.reshape(-1, 1))
# minmaxdata_df = pd.DataFrame(minmaxdata_1, columns = data.columns)
# minmaxdata_df.reshape(-1, 1)

uG_data = np.array([0]*20 + [0.5] + [0]*65)
uT_data = np.array([0]*40 + [0.75*1.4263] + [0]*45)
G_T_init= np.array([0.75*1.4263])

up_data = np.append(new_G_vol2,uG_data)
up_data = np.append(up_data,uT_data)
up_data = np.append(up_data,G_T_init)
up_data = np.append(up_data,gg_values_ar)

data_fit = scaler.fit(up_data.reshape(-1, 1))
# CTM_vol_scaled = scaler.transform(new_G_vol2.reshape(-1, 1))

# instead of max_data use scaler.transform

#CTM PINN
class PINN_CTM(nn.Module):
    def __init__(self, input_size, hidden_size_1, hidden_size_2, output_size):
        super(PINN_CTM, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size_1), nn.SiLU(),
            nn.Linear(hidden_size_1, hidden_size_1), nn.SiLU(),
            nn.Linear(hidden_size_1, hidden_size_1), nn.SiLU(),
            nn.Linear(hidden_size_1, hidden_size_1), nn.SiLU(),
            nn.Linear(hidden_size_1, output_size), nn.Softplus()
        )
        #Softplus makes tha variables positive but does not affect the parameter 
        
        # Initialize the parameters
        # Why initalize parameters in TD Code (TD = time dependant)
        # Is 0.1 the initial values instead of allowing it to randomize - why?
        # Dont use random values, set initial case for the parameters (0.1) -- possible for some parameters to be greater than 1 but none will be less than 0
        initial_values = torch.tensor([0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1])
        self.params = nn.Parameter(initial_values)  # Learnable parameters (excluding sMT)
        # self.params = nn.Parameter(torch.rand(9))
        
        # Define a secondary neural network to model time-varying sMT
#sMT PINN - 2nd PINN
        self.sMT_net = nn.Sequential(
            nn.Linear(1, hidden_size_2), nn.SiLU(),
            nn.Linear(hidden_size_2, hidden_size_2), nn.SiLU(),
            nn.Linear(hidden_size_2, hidden_size_2), nn.SiLU(),
            nn.Linear(hidden_size_2, 1), nn.Softplus()  # Outputs sMT at each time step
        )

    def forward(self, x):
        return self.net(x)
# Does SiLU not make the values automatically positive? 

    def sMT(self, t):
        return torch.abs(self.sMT_net(t))  # Ensure sMT is positive

# Training function
def train_pinn_var(model, 
                   t_train, 
                   sum_data,
                   gem_constr,
                   uT_data,
                   G_T_init,
                   num_epochs, 
                   learning_rate
                   ):
    
    # Define the loss function (MSE for the PINN)
	criterion = nn.MSELoss()

    # Define the optimizer
	optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Define the learning rate scheduler
	scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=50, factor=0.5, verbose=True)
    
    # Write the loss and params to a list
	epoch_list = []
	loss_list = []
	
	pC_list = []
	pTdT_list = []
	kTC_list = []
	kGT_list = []
	kGM_list = []
	kGC_list = []
	sMT_list = []
	sCT_list = []
	dM_list = []
	rM_list = [] 

    # Training loop
	for epoch in range(num_epochs):
        # Convert to PyTorch tensors
		t_train = torch.FloatTensor(t_train.reshape(-1, 1))
		sum_tensor = torch.FloatTensor(sum_data.reshape(-1, 1))
		gem_constr_tensor = torch.FloatTensor(gem_constr.reshape(-1, 1))
		uT_data = torch.FloatTensor(uT_data.reshape(-1, 1))
		G_T_init = torch.FloatTensor(G_T_init.reshape(-1, 1))
		
		t_train.requires_grad_()

        # Forward pass
		NN = model(t_train)
        #Calls the first PINN
        
        # Why has below been commented out? -- is it bc SiLU was added to output?
        # mm = nn.ReLU() # Ensure the model varaibles are positive

		C_p, T_p, M_p = torch.split(NN, 1, dim=1) # Sepreates into columns to predict
		N_p = torch.sum(torch.stack([C_p, T_p, M_p]), dim=0)

		C_ones = torch.ones_like(C_p)
		T_ones = torch.ones_like(T_p)
		M_ones = torch.ones_like(M_p)

        # Compute the gradients of the variables
		C_p_t = grad(C_p, t_train, C_ones, create_graph=True)[0]
		T_p_t = grad(T_p, t_train, T_ones, create_graph=True)[0]
		M_p_t = grad(M_p, t_train, M_ones, create_graph=True)[0]

		G = gem_constr_tensor
        
        # sMT is now time-varying, computed from the secondary neural network
        #Calls the TV 
        # How does it know that from this part of the code
		sMT = model.sMT(t_train)
        
        # Ensure the other model parameters are positive
		param_reg = torch.abs(model.params)

		pC = param_reg[0]
		pTdT = param_reg[1]
		kTC = param_reg[2]
		kGT = param_reg[3]
		kGM = param_reg[4]
		kGC = param_reg[5]
		# sMT = param_reg[6]
		sCT = param_reg[6]
		dM = param_reg[7]
		rM = param_reg[8]
        
        # Data loss: minimize |(sum of all predicted variables) - tumor vol data|
		sum_loss = criterion(N_p, sum_tensor)
        
        # Residual loss
		C_loss1 = criterion(C_p_t[0:40], (pC * C_p[0:40] - kGC * C_p[0:40] * G[0:40] ))
		T_loss1 = criterion(T_p_t[0:40], (uT_data[0:40]  ))
		M_loss1 = criterion(M_p_t[0:40], (rM * C_p[0:40] - kGM *M_p[0:40]*G[0:40] - dM*M_p[0:40]))

        # C_loss1 = criterion(C_p_t[0:40], (pC * C_p[0:40] - kTC * C_p[0:40]*T_p_c[0:40] - kGC * C_p[0:40] * G[0:40] ))
        # T_loss1 = criterion(T_p_t[0:40], (uT_data[0:40] + pTdT * T_p_c[0:40] - sCT * T_p_c[0:40] * C_p[0:40] - sMT*T_p_c[0:40]*M_p[0:40] - kGT*T_p_c[0:40]*G[0:40]))
        # M_loss1 = criterion(M_p_t[0:40], (rM * C_p[0:40] - kGM *M_p[0:40]*G[0:40] - dM*M_p[0:40]))

		C_loss2 = criterion(C_p_t[40:], (pC * C_p[40:] - kTC * C_p[40:]*T_p[40:] - kGC * C_p[40:] * G[40:] ))
		T_loss2 = criterion(T_p_t[40:], (uT_data[40:] + pTdT * T_p[40:] - sCT * T_p[40:] * C_p[40:] - sMT[40:]*T_p[40:]*M_p[40:] - kGT*T_p[40:]*G[40:]))
		M_loss2 = criterion(M_p_t[40:], (rM * C_p[40:] - kGM *M_p[40:]*G[40:] - dM*M_p[40:]))

        # Initial conditions loss
		C_init_loss = criterion(C_p[0], 0.998873334*sum_tensor[0])
		M_init_loss = criterion(M_p[0], (1-0.998873334)*sum_tensor[0])
		T_init_loss = criterion(T_p[0:40], 0*sum_tensor[0])
        # rM_init_loss = criterion(rM[0:40], rM[0])

		T_14_loss = criterion(T_p[40], G_T_init[0])

		C_17_loss = criterion(C_p[55], 0.957549863*sum_tensor[55])
		M_17_loss = criterion(M_p[55], 0.024272336*sum_tensor[55])
		T_17_loss = criterion(T_p[55], 0.018177801*sum_tensor[55])

		C_23_loss = criterion(C_p[-1], 0.956654786*sum_tensor[-1])
		M_23_loss = criterion(M_p[-1], 0.042562266*sum_tensor[-1])
		T_23_loss = criterion(T_p[-1], 0.000782948*sum_tensor[-1])
       
        # Total loss: residual loss + data loss + initial conditions loss
		total_loss = (sum_loss + 
					  C_loss1 + T_loss1 + M_loss1 + 
					  C_loss2 + T_loss2 + M_loss2 + 
					  C_init_loss + M_init_loss + 150*T_init_loss + 100*T_14_loss + 
					  100*C_17_loss + 100*M_17_loss + 120*T_17_loss +
					  100*C_23_loss + 100*M_23_loss + 110*T_23_loss
					 )
        # T_init_loss + 100*rM_init_loss +

        # Backward pass and optimization
		optimizer.zero_grad()
		total_loss.backward()
		optimizer.step()
        
        # Update the learning rate based on the validation loss
		scheduler.step(total_loss)
        
        # Print progress
		if (epoch + 1) % 200 == 0:
			loss_item = round(total_loss.item(), 10)
			sMT_values = model.sMT(t_train).detach().numpy().flatten()
			param_item = param_reg.data.numpy()
			epoch_list.append(epoch + 1)
			loss_list.append(loss_item)
			sMT_list.append(sMT_values)
			pC_list.append(param_item[0])
			pTdT_list.append(param_item[1])
			kTC_list.append(param_item[2])
			kGT_list.append(param_item[3])
			kGM_list.append(param_item[4])
			kGC_list.append(param_item[5])
			# sMT_list.append(param_item[6])
			sCT_list.append(param_item[6])
			dM_list.append(param_item[7])
			rM_list.append(param_item[8])
			
	print("epoch:",*["%.8f"%(x) for x in epoch_list[0:len(epoch_list)]])
	print("loss:",*["%.8f"%(x) for x in loss_list[0:len(loss_list)]])
	print("pC:",*["%.8f"%(x) for x in pC_list[0:len(pC_list)]])
	print("pTdT:",*["%.8f"%(x) for x in pTdT_list[0:len(pTdT_list)]])
	print("kTC:",*["%.8f"%(x) for x in kTC_list[0:len(kTC_list)]])
	print("kGT:",*["%.8f"%(x) for x in kGT_list[0:len(kGT_list)]])
	print("kGM:",*["%.8f"%(x) for x in kGM_list[0:len(kGM_list)]])
	print("kGC:",*["%.8f"%(x) for x in kGC_list[0:len(kGC_list)]])
	# print("sMT:",*["%.8f"%(x) for x in sMT_list[0:len(sMT_list)]])
	print("sCT:",*["%.8f"%(x) for x in sCT_list[0:len(sCT_list)]])
	print("dM:",*["%.8f"%(x) for x in dM_list[0:len(dM_list)]])
	print("rM:",*["%.8f"%(x) for x in rM_list[0:len(rM_list)]])

	print('Training completed.')

# training the networks

if __name__ == "__main__":
    ############################################################## 
    # Model 1
    ##############################################################

	t_train = new_tt
	sum_data_sc = data_fit.transform(new_G_vol2.reshape(-1, 1)) #CTM_vol_scaled #new_G_vol2 / max_data  # Target sum constraint
	G_constr_sc = data_fit.transform(gg_values_ar.reshape(-1, 1)) #gg_values_ar/max_data
	
	# uG_data = np.array([0]*20 + [0.5] + [0]*65)
	# uT_data = np.array([0]*40 + [0.75*1.4263] + [0]*45)
	
	
	uG_data_sc = data_fit.transform(uG_data.reshape(-1, 1))#uG_data/max_data
	uT_data_sc = data_fit.transform(uT_data.reshape(-1, 1)) #uT_data/max_data
	
	G_T_init_sc= data_fit.transform(G_T_init.reshape(-1, 1))
	
	# Create and train the PINN model
	input_size = 1
	hidden_size_1 = 100  # 200
	hidden_size_2 = 200  # 200
	output_size = 3
	num_epochs = 20000  # 30000
	learning_rate = 1e-3  # 1e-4
	# How to know which LR is better 
	model = PINN_CTM(input_size, hidden_size_1, hidden_size_2, output_size)
	train_pinn_var(model,
	               t_train,
	               sum_data_sc,
	               G_constr_sc,
	               uT_data_sc,
	               G_T_init_sc,
	               num_epochs,  
	               learning_rate
	               )
	
	# Test the trained model
	t_test = new_tt
	t_test = torch.FloatTensor(t_test.reshape(-1, 1))
	N_pred = model(t_test).detach().numpy()
	
	C_pred = data_fit.inverse_transform(N_pred[:, 0].reshape(-1, 1)) #* max_data
	T_pred = data_fit.inverse_transform(N_pred[:, 1].reshape(-1, 1)) #* max_data
	M_pred = data_fit.inverse_transform(N_pred[:, 2].reshape(-1, 1)) #* max_data

	## New part of code -- why detac and flatten - what does this change/mean from the graph
	sMT_pred = model.sMT(t_test).detach().numpy().flatten()

	print("timepoints:",*["%.10f"%(x) for x in t_test[0:len(new_tt)]])
	print("ctmvol:",*["%.10f"%(x) for x in new_G_vol2[0:len(new_tt)]])
	print("cancercells:",*["%.10f"%(x) for x in C_pred[0:len(new_tt)]])
	print("tcells:",*["%.10f"%(x) for x in T_pred[0:len(new_tt)]])
	print("mdscs:",*["%.10f"%(x) for x in M_pred[0:len(new_tt)]])
	print("supp:",*["%.10f"%(x) for x in sMT_pred[0:len(new_tt)]])


##########################################################################################################


























