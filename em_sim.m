%% EM and error bounds | EM and error bounds
% Compares EM and its variations free energy against the derived
% theoretical bounds from
% R. Caprio, A.M. Johansen. Fast convergence of the Expectation
% Maximization algorithm under a logarithmic Sobolev inequality.
% (Figure 1, Supplementary Material)

%%%% Setup %%%%
% Y | X ~ N(X,a) ; X ~ N(theta,b)
% Therefore, we can compute
% ell(theta,x) = -(y-x)^2/(2a) - (x-theta)^2/(2b)
% pi_theta = X | Y ~ N(theta+b/(a+b) * (y-theta), b-b^2/(a+b)) 
% Z_theta = Y ~ N(theta,a+b) 
% The MLE is equal to the average


clear all
a = .75; b = .20;
y1 = 30; y2 = 30; m = 2;
theta_star = (y1+y2)/2;

% Find L_theta, L_x, lambda %
% Since Hess(-ell) = [(1/a+1/b), -1/b; -1/b, 1/b], we have 
Ltheta = m/b;
lambda = min(1/a+1/b, (3*a+b-sqrt(9*a^2-2*a*b+b^2))/(2*b));
Lx = 1/a+1/b;
L=max(Lx,Ltheta);

%%%% EM %%%%
% EM just replaces theta at each iteration with the mean of this posterior

K = 75; % No. of EM iterations
Kem = K;
thetas = zeros(1,K+1); thetas(1)= 0; % EM iterates storage
% EM
for k=1:K
    thetas(k+1) = (thetas(k) + b./(a+b).*(y1-thetas(k)))/2 + (thetas(k) + b./(a+b).*(y2-thetas(k)))/2;
end
% EM's Free Energy
Fs = -log(pdf('Normal',y1,thetas(2:K+1),a+b))-log(pdf('Normal',y2,thetas(2:K+1),a+b)) + log(pdf('Normal',y1,theta_star,a+b))+ log(pdf('Normal',y2,theta_star,a+b));
F0star = - log(pdf('Normal',y1,thetas(1),a+b))- log(pdf('Normal',y2,thetas(1),a+b)) + log(pdf('Normal',y1,theta_star,a+b))+ log(pdf('Normal',y2,theta_star,a+b));
% %%
% %%%% Gradient-EM %%%%
Kgrem = 750;
thetasgr = zeros(1,Kgrem+1); thetasgr(1)= 0; % Gradient EM iterates storage
hgrem = 1/(8*L);
for k=1:Kgrem
    mu_pi_1 = thetasgr(k) + (b / (a + b)) * (y1 - thetasgr(k));
    mu_pi_2 = thetasgr(k) + (b / (a + b)) * (y2 - thetasgr(k));
    thetasgr(k+1) = thetasgr(k) + hgrem.*((mu_pi_2-thetasgr(k))/b+(mu_pi_1-thetasgr(k))/b);
end
% Gradient EM's Free Energy
Fsgr = -log(pdf('Normal',y1,thetasgr(2:Kgrem+1),a+b))-log(pdf('Normal',y2,thetasgr(2:Kgrem+1),a+b)) + log(pdf('Normal',y1,theta_star,a+b))+ log(pdf('Normal',y2,theta_star,a+b));

%%%% Our bounds %%%%
%%% EM %%%
% Bound of Proposition 1 %
error_bound_looser = (1-lambda/Ltheta).^(1:(K)).*F0star;

%%%% Bound of Theorem 2 %%%%

% Find optimal sequence of hs and compute error bound %

error_bound = zeros(1,K);
for k=1:K
    B_opt = B_opt_calculate(k,thetas,a,b,y1,y2,Lx);
    hs_opt = optimize_hs(k,lambda,Ltheta,Lx,B_opt,F0star);
    hssum_opt = cumsum(hs_opt);
    %
    pseudo_bias = zeros(1,k);
    for t=1:k
        partial = 0;
        for j=1:t
            if k-(j+1)>0
                partialhssum = sum(hs_opt(j+1:t));
            else
                partialhssum = 0;
            end
            partial=partial+hs_opt(j)^2*exp(-lambda.*partialhssum+j*lambda/Ltheta);
        end
        pseudo_bias(t) = B_opt*exp(-t*lambda/Ltheta)*partial;
    end
    %
    error_bound(k) = (1-lambda/Ltheta).^(k).*exp(-hssum_opt(k).*lambda).*F0star+pseudo_bias(k);
end

%%% Gradient EM %%%
error_bound_gr = (1-lambda.*hgrem).^(1:(Kgrem)).*F0star;


mean(error_bound - Fs)

error_bound_plot = [F0star,error_bound]; 
error_bound_looser_plot=[F0star,error_bound_looser]; 
Fs_plot = [F0star,Fs]; 
Fsgr_plot = [F0star,Fsgr];
error_bound_gr_plot=[F0star,error_bound_gr];


plot(Fs_plot, 'k', 'LineWidth', 1.5); % Solid black line with appropriate thickness
hold on
plot(error_bound_plot, '-.k', 'LineWidth', 1.5); % Dashed black line
plot(error_bound_looser_plot, '--k', 'LineWidth', 1.5); % Dash-dot black line
title('EM', 'FontWeight', 'normal');



% Langevin EM, SOUL, PGD
%%%% Langevin-EM %%%%
Klem = 750;
thetaslem = zeros(1,Klem+1); thetaslem(1)= 0; % Gradient EM iterates storage
qlem_mean = [0,0]; qlem_var = [1,1]; hlem = 1/(8*L);

mu_star = [thetaslem(1) + (b / (a + b)) * (y1 - thetaslem(1)), thetaslem(1) + (b / (a + b)) * (y2 - thetaslem(1))]; 
s_star = b-b^2/(a+b); s_star = [s_star,s_star];
F0star2 = - log(pdf('Normal',y1,thetaslem(1),a+b)) - log(pdf('Normal',y2,thetaslem(1),a+b)) + log(pdf('Normal',y1,theta_star,a+b))+ log(pdf('Normal',y2,theta_star,a+b))+klgaussians(mu_star,s_star,[0,0],[1,1]);

% Langevin EM is setting theta to the mean of the Langevin distribution
% step on the posterior (Wibisono 2018 Ex4)
for k=1:Klem

    thetaslem(k+1) = mean(qlem_mean);

    % Mean and var of posterior to target
    mu_star = [thetaslem(k+1) + (b / (a + b)) * (y1 - thetaslem(k+1)), thetaslem(k+1) + (b / (a + b)) * (y2 - thetaslem(k+1))];
    % Mean and var of Langevin step (still Gaussian)
    [qlem_mean, qlem_var] = langevinstep(qlem_mean,qlem_var,mu_star,s_star,hlem);

end

Fslem = klgaussians(qlem_mean,qlem_var,mu_star,s_star) -log(pdf('Normal',y1,thetasgr(2:Klem+1),a+b))-log(pdf('Normal',y2,thetasgr(2:Klem+1),a+b)) + log(pdf('Normal',y1,theta_star,a+b))+ log(pdf('Normal',y2,theta_star,a+b));

%%%% SOUL %%%%
Ksoul = 750;
thetasoul = zeros(1,Ksoul+1); thetasoul(1)= 0; % SOUL iterates storage
qsoul_mean = [0,0]; qsoul_var = [1,1]; hsoul = 1/(8*L);

for k=1:Ksoul
    thetasoul(k+1) = thetasoul(k) + hsoul.*(mean(qsoul_mean-thetasoul(k))/b);
    
    % Mean and var of posterior to target
    mu_star = [thetasoul(k+1) + (b / (a + b)) * (y1 - thetasoul(k+1)), thetasoul(k+1) + (b / (a + b)) * (y2 - thetasoul(k+1))];
    % Mean and var of Langevin step (still Gaussian)
    [qsoul_mean, qsoul_var] = langevinstep(qsoul_mean,qsoul_var,mu_star,s_star,hsoul);

end

Fssoul = klgaussians(qsoul_mean,qsoul_var,mu_star,s_star) -log(pdf('Normal',y1,thetasoul(2:Ksoul+1),a+b))-log(pdf('Normal',y2,thetasoul(2:Ksoul+1),a+b)) + log(pdf('Normal',y1,theta_star,a+b))+ log(pdf('Normal',y2,theta_star,a+b));

%%%% PGD %%%%
Kpgd = Ksoul;
thetaspgd = zeros(1,Kpgd+1); thetaspgd(1)= 0; % PGD iterates storage
qpgd_mean = [0,0]; qpgd_var = [1,1]; hpgd = 1/(8*L);

for k=1:Kpgd
    
    thetaspgd(k+1) = thetaspgd(k) + hpgd.*(mean(qpgd_mean-thetaspgd(k))/b);

    % Mean and var of posterior to target
    mu_star = [thetaspgd(k) + (b / (a + b)) * (y1 - thetaspgd(k)), thetaspgd(k) + (b / (a + b)) * (y2 - thetaspgd(k))];
    % Mean and var of Langevin step (still Gaussian)
    [qpgd_mean, qpgd_var] = langevinstep(qpgd_mean,qpgd_var,mu_star,s_star,hpgd);

end
mu_star = [thetaspgd(Kpgd+1) + (b / (a + b)) * (y1 - thetaspgd(Kpgd+1)), thetaspgd(k) + (b / (a + b)) * (y2 - thetaspgd(Kpgd+1))];
[qpgd_mean, qpgd_var] = langevinstep(qpgd_mean,qpgd_var,mu_star,s_star,hpgd);
Fspgd = klgaussians(qpgd_mean,qpgd_var,mu_star,s_star)-log(pdf('Normal',y1,thetaspgd(2:Kpgd+1),a+b))-log(pdf('Normal',y2,thetaspgd(2:Kpgd+1),a+b)) + log(pdf('Normal',y1,theta_star,a+b))+ log(pdf('Normal',y2,theta_star,a+b));

%%%% Our bounds %%%%

%%% Langevin EM %%%

% Compute B for Langevin EM %
C_opt_lem = zeros(1,Klem); N = 1e6;  % Number of MC samples
for k=1:(Klem-1)
    t=thetaslem(k);
    mu_pi_1 = t + (b / (a + b)) * (y1 - t); % Mean of X_k ~ pi_{theta_k}
    mu_pi_2 = t + (b / (a + b)) * (y2 - t); % Mean of X_k ~ pi_{theta_k}
    sigma_pi = sqrt(b - (b^2 / (a + b))); % StdDev of X_k ~ pi_{theta_k}
    X_samples_1 = mu_pi_1 + sigma_pi * randn(N, 1); % Generate X ~ N(mu_pi_1, sigma_pi_sq)
    X_samples_2 = mu_pi_1 + sigma_pi * randn(N, 1); % Generate X ~ N(mu_pi_2, sigma_pi_sq)
    Z_samples = ((y1 - X_samples_1) / a - (X_samples_1 - t) / b).^2 + ((y2 - X_samples_2) / a - (X_samples_2 - t) / b).^2; % MC estimate of E|nabla_x ell(theta_{k+1},X_k|^2    
    C_opt_lem(k) = mean(Z_samples);
end
B_opt_lem=(8.*Lx^2+max(C_opt_lem).*Lx./4);

error_bound_lem = exp(-(1:Klem).*lambda.*hlem).*F0star2 + hlem^2*B_opt_lem/(1-exp(-lambda*(hlem+1/Ltheta)));

Fslem_plot = [F0star2,Fslem];
error_bound_lem_plot = [F0star2,error_bound_lem];

%%% SOUL %%%

error_bound_soul = exp(-(1:Ksoul).*lambda.*hsoul).*F0star2 + hsoul^2*L^2*12/(1-exp(-lambda*(hsoul)));

Fssoul_plot = [F0star2,Fssoul];
error_bound_soul_plot = [F0star2,error_bound_soul];

%%% PGD %%%

error_bound_pgd = exp(-(1:Kpgd).*lambda.*hpgd).*F0star2 + hpgd^2*L^2*12/(1-exp(-lambda*(hpgd)));

Fspgd_plot = [F0star2,Fspgd];
error_bound_pgd_plot = [F0star2,error_bound_pgd];





%%% Plots %%%
error_bound_plot = [F0star,error_bound]; 
error_bound_looser_plot=[F0star,error_bound_looser]; 
Fs_plot = [F0star,Fs]; 
Fsgr_plot = [F0star,Fsgr];
error_bound_gr_plot=[F0star,error_bound_gr];

figure; 

subplot(2,3,1); % Create a subplot (1 row, 2 columns, first plot)

plot(Fs_plot, 'k', 'LineWidth', 1.5); % Solid black line with appropriate thickness
hold on
plot(error_bound_plot, '-.k', 'LineWidth', 1.5); % Dashed black line
plot(error_bound_looser_plot, '--k', 'LineWidth', 1.5); % Dash-dot black line
title('EM', 'FontWeight', 'normal');

grid on; 
grid minor; % Finer grid for better readability
set(gca, 'GridAlpha', 0.3, 'MinorGridAlpha', 0.2);
box off;
axis square;
% Remove duplicate zero from the y-axis
yt = yticks();  % Get current y-ticks
yt(yt == 0) = [];  % Remove zero
yticks(yt);  % Update the y-ticks without zero
xlim([0,Kem])

set(gcf, 'Position', [100, 100, 800, 400]); % Set figure size (adjust as needed)
set(gca, 'LooseInset', max(get(gca, 'TightInset'), 0.02)); % Remove extra space


subplot(2,3,2); % Second plot in the second column
plot(Fsgr_plot, 'k', 'LineWidth', 1.5); % Solid black line
hold on
plot(error_bound_gr_plot, '--k', 'LineWidth', 1.5); % Dash-dot black line
%hold on
%plot(Fslem_plot)
title('Gradient EM', 'FontWeight', 'normal');


grid on; 
grid minor;
set(gca, 'GridAlpha', 0.3, 'MinorGridAlpha', 0.2);
box off;
yt = yticks();  % Get current y-ticks
yt(yt == 0) = [];  % Remove zero
%yt(yt == 700) = [];  % Remove zero
yticks(yt);  % Update the y-ticks without zero
xlim([0,Kgrem])
axis square;


set(gcf, 'Position', [100, 100, 800, 400]); % Set figure size (adjust as needed)
set(gca, 'LooseInset', max(get(gca, 'TightInset'), 0.02)); % Remove extra space





subplot(2,3,4); % Create a subplot (1 row, 2 columns, first plot)

plot(Fslem_plot, 'k', 'LineWidth', 1.5); % Solid black line with appropriate thickness
hold on
plot(error_bound_lem_plot, '--k', 'LineWidth', 1.5); % Dash-dot black line
title('Langevin EM', 'FontWeight', 'normal');

grid on; 
grid minor; % Finer grid for better readability
set(gca, 'GridAlpha', 0.3, 'MinorGridAlpha', 0.2);
box off;
axis square;
% Remove duplicate zero from the y-axis
yt = yticks();  % Get current y-ticks
yt(yt == 0) = [];  % Remove zero
yticks(yt);  % Update the y-ticks without zero
xlim([0,Klem])


set(gcf, 'Position', [100, 100, 800, 400]); % Set figure size (adjust as needed)
set(gca, 'LooseInset', max(get(gca, 'TightInset'), 0.02)); % Remove extra space


subplot(2,3,5); % Second plot in the second column
plot(Fssoul_plot, 'k', 'LineWidth', 1.5); % Solid black line
hold on
plot(error_bound_soul_plot, '--k', 'LineWidth', 1.5); % Dash-dot black line
title('Alternating Gradient Descent', 'FontWeight', 'normal');

grid on; 
grid minor;
set(gca, 'GridAlpha', 0.3, 'MinorGridAlpha', 0.2);
box off;
yt = yticks();  % Get current y-ticks
yt(yt == 0) = [];  % Remove zero
%yt(yt == 700) = [];  % Remove zero
yticks(yt);  % Update the y-ticks without zero
xlim([0,Ksoul])
axis square;

set(gcf, 'Position', [100, 100, 800, 400]); % Set figure size (adjust as needed)
set(gca, 'LooseInset', max(get(gca, 'TightInset'), 0.02)); % Remove extra space

subplot(2,3,6); % Second plot in the second column
plot(Fspgd_plot, 'k', 'LineWidth', 1.5); % Solid black line
hold on
plot(error_bound_pgd_plot, '--k', 'LineWidth', 1.5); % Dash-dot black line
title('Gradient Descent', 'FontWeight', 'normal');

grid on; 
grid minor;
set(gca, 'GridAlpha', 0.3, 'MinorGridAlpha', 0.2);
box off;
yt = yticks();  % Get current y-ticks
yt(yt == 0) = [];  % Remove zero
%yt(yt == 700) = [];  % Remove zero
yticks(yt);  % Update the y-ticks without zero
xlim([0,Kpgd])
axis square;


set(gcf, 'Position', [100, 100, 800, 400]); % Set figure size (adjust as needed)
set(gca, 'LooseInset', max(get(gca, 'TightInset'), 0.02)); % Remove extra space





































%%

function [mu_up, s_up] = langevinstep(mu,s,mu_star,s_star,h)
    mu_up = (1-h./s_star).*mu + h.*mu_star./s_star;
    s_up = s.*(1-h./s_star).^2 + 2.*h;
end

function kl = klgaussians(mu1,s1,mu2,s2)
    kl = log(s1./s2) + (s1+(mu1-mu2).^2)./(2.*s2);
    kl = sum(kl);
end


%%

function optimal_hs = optimize_hs(K, lambda, Ltheta, Lx, B, F0star)

    % Initial guess (e.g., uniform values)
    hs0 = ones(1,K).*1/(15*Lx);   

    % Define lower and upper bounds (ensuring positivity)
    lb = zeros(1, K);  % Lower bound (hs ≥ 0)
    ub = ones(1,K).*1/(4*Lx);    

    % Optimization options
    options = optimoptions('fmincon', 'Algorithm', 'sqp', 'Display', 'off');

    % Run optimization
    optimal_hs = fmincon(@(hs) objective_function(hs, K, lambda, Ltheta, B, F0star), ...
                          hs0, [], [], [], [], lb, ub, [], options);
end

% Objective function to minimize
function err = objective_function(hs, K, lambda, Ltheta, B, F0star)
    pseudo_bias = zeros(1, K);

    % Compute pseudo_bias
    for k = 1:K
        partial = 0;
        for j = 1:k
            if k - (j + 1) > 0
                partialhssum = sum(hs(j+1:k));
            else
                partialhssum = 0;
            end
            partial=partial+hs(j)^2*exp(-lambda.*partialhssum+j*lambda/Ltheta);
        end
        pseudo_bias(k) = B * exp(-k * lambda / Ltheta) * partial;
    end

    % Compute error_bound
    hssum = sum(hs);
    error_bound = (1 - lambda / Ltheta).^(K) .* exp(-hssum * lambda) .* F0star + pseudo_bias(K);

    % Define objective as sum of squared errors
    err = error_bound;
end

%%
function B_opt = B_opt_calculate(Kem,thetas,a,b,y1,y2,Lx)

C_opt = zeros(1,Kem); N = 1e6;  % Number of MC samples
for k=1:(Kem-1)
    t=thetas(k);
    mu_pi_1 = t + (b / (a + b)) * (y1 - t); % Mean of X_k ~ pi_{theta_k}
    mu_pi_2 = t + (b / (a + b)) * (y2 - t); % Mean of X_k ~ pi_{theta_k}
    sigma_pi = sqrt(b - (b^2 / (a + b))); % StdDev of X_k ~ pi_{theta_k}
    X_samples_1 = mu_pi_1 + sigma_pi * randn(N, 1); % Generate X ~ N(mu_pi_1, sigma_pi_sq)
    X_samples_2 = mu_pi_1 + sigma_pi * randn(N, 1); % Generate X ~ N(mu_pi_2, sigma_pi_sq)
    Z_samples = ((y1 - X_samples_1) / a - (X_samples_1 - t) / b).^2 + ((y2 - X_samples_2) / a - (X_samples_2 - t) / b).^2; % MC estimate of E|nabla_x ell(theta_{k+1},X_k|^2    
    C_opt(k) = mean(Z_samples);
end
B_opt=(8.*Lx^2+max(C_opt).*Lx./4);


end





