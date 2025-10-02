% main.m
clear; clc; close all;

%% 
data.n_class=2;
dataset='gisette';  

load(['data\',dataset,'\train\sample']);
load(['data\',dataset,'\train\label']);
sample = full(sampleTrain);
label = full(labelTrain);
X_train=sample;  
y_train=label;  

load(['data\',dataset,'\test\sample']);
load(['data\',dataset,'\test\label']);
sample = full(sampleTest);
label = full(labelTest);
X_test=sample;
y_test=label;



%% 
[num_train, dim] = size(X_train); 
w0 = normrnd(0,1,dim,1);   
max_iter = 50;          
lambda = 1/num_train;      
% lambda = 1e-4;           


%% Conjugate gradient with variance reduction £¨CGVR£© 
tic
mini_batch = floor(sqrt(num_train));    
num_of_epoch = floor(num_train / mini_batch);   
[w_opt, fvalue_CGVR, Accuracy_test_CGVR, test_error_CGVR] = CGVR(X_train, y_train, X_test, y_test, w0, lambda, mini_batch, num_of_epoch, max_iter,num_train);
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
toc


%%  Fletcher-Reeves Conjugate Gradient (FR-CG)   
tic          
[w_opt_fr, fvalue_CG, Accuracy_test_CG, test_error_CG] = CG(X_train, y_train, X_test, y_test, w0, lambda, max_iter);
toc



%%  Stochastic Conjugate Gradient Algorithm (SCGA) 
tic
mini_batch = floor(sqrt(num_train));    
[w_opt_scga, fvalue_SCGA, Accuracy_test_SCGA, test_error_SCGA] = SCGA(X_train, y_train, X_test, y_test, w0, lambda, mini_batch, max_iter);
toc



%%  Accelerated Conjugate Gradient (ACG) 
tic
[w_opt_acg, fvalue_ACG, Accuracy_test_ACG, test_error_ACG] = ACG(X_train, y_train, X_test, y_test, w0, lambda, max_iter);
toc



%%  Accelerated Stochastic Conjugate Gradient (ASCG) 
tic
% lambda = 1/num_train;      
% mini_batch = 2^8;          
num_of_epoch = floor(num_train / mini_batch);    
[w_opt_ascg, fvalue_ASCG, Accuracy_test_ASCG, test_error_ASCG] = ASCG(X_train, y_train, X_test, y_test, w0, lambda, mini_batch, num_of_epoch, max_iter);
toc



%% Epochs VS the value of function
figure(1)
maker_index=1:5:max_iter;
curve_1=semilogy(fvalue_CG,'-d','Color',[0/256 148/256 255/256],'MarkerIndices',maker_index,'LineWidth',1.5); hold on
set(curve_1,'MarkerFaceColor',get(curve_1,'color'));
curve_2=semilogy(fvalue_CGVR,'-p','Color',[207/256 185/256 158/256],'MarkerIndices',maker_index,'LineWidth',1.5); hold on
set(curve_2,'MarkerFaceColor',get(curve_2,'color'));
curve_3=semilogy(fvalue_ACG,'-o','Color',[0/256 141/256 0/256],'MarkerIndices',maker_index,'LineWidth',1.5); hold on
set(curve_3,'MarkerFaceColor',get(curve_3,'color'));
curve_4=semilogy(fvalue_SCGA,'-s','Color',[255/256 140/256 0/256],'MarkerIndices',maker_index,'LineWidth',1.5); hold on
set(curve_4,'MarkerFaceColor',get(curve_4,'color'));
curve_5=semilogy(fvalue_ASCG,'-H','Color',[229/256 8/256 106/256],'MarkerIndices',maker_index,'LineWidth',1.5); hold on
set(curve_5,'MarkerFaceColor',get(curve_5,'color'));
title('gisette','fontsize',15);
xlabel('Number of effective passes','fontsize',15);   % epoch
ylabel('F(x_k)','fontsize',15); 
legend('CG','CGVR','ACG','SCGA','ASCG');
box on
grid minor



%% Epochas VS the testing accuracy
figure(2)
curve_1=plot(Accuracy_test_CG,'-d','Color',[0/256 148/256 255/256],'MarkerIndices',maker_index,'LineWidth',1.5); hold on
set(curve_1,'MarkerFaceColor',get(curve_1,'color'));
curve_2=plot(Accuracy_test_CGVR,'-p','Color',[207/256 185/256 158/256],'MarkerIndices',maker_index,'LineWidth',1.5); hold on
set(curve_2,'MarkerFaceColor',get(curve_2,'color'));
curve_3=plot(Accuracy_test_ACG,'-o','Color',[0/256 141/256 0/256],'MarkerIndices',maker_index,'LineWidth',1.5); hold on
set(curve_3,'MarkerFaceColor',get(curve_3,'color'));
curve_4=plot(Accuracy_test_SCGA,'-s','Color',[255/256 140/256 0/256],'MarkerIndices',maker_index,'LineWidth',1.5); hold on
set(curve_4,'MarkerFaceColor',get(curve_4,'color'));
curve_5=plot(Accuracy_test_ASCG,'-H','Color',[229/256 8/256 106/256],'MarkerIndices',maker_index,'LineWidth',1.5); hold on
set(curve_5,'MarkerFaceColor',get(curve_5,'color'));
title('gisette','fontsize',15);
xlabel('Number of effective passes','fontsize',15);   % epoch
ylabel('Test Accuracy','fontsize',15); 
legend('CG','CGVR','ACG','SCGA','ASCG');
box on
grid minor


%% Epochs VS Test Error Rate
figure(3)
curve_1 = plot(test_error_CG, '-d', 'Color', [0/256 148/256 255/256], 'MarkerIndices', maker_index, 'LineWidth', 1.5); hold on
set(curve_1, 'MarkerFaceColor', get(curve_1, 'color'));
curve_2 = plot(test_error_CGVR, '-p', 'Color', [207/256 185/256 158/256], 'MarkerIndices', maker_index, 'LineWidth', 1.5); hold on
set(curve_2, 'MarkerFaceColor', get(curve_2, 'color'));
curve_3 = plot(test_error_ACG, '-o', 'Color', [0/256 141/256 0/256], 'MarkerIndices', maker_index, 'LineWidth', 1.5); hold on
set(curve_3, 'MarkerFaceColor', get(curve_3, 'color'));
curve_4 = plot(test_error_SCGA, '-s', 'Color', [255/256 140/256 0/256], 'MarkerIndices', maker_index, 'LineWidth', 1.5); hold on
set(curve_4, 'MarkerFaceColor', get(curve_4, 'color'));
curve_5 = plot(test_error_ASCG, '-H', 'Color', [229/256 8/256 106/256], 'MarkerIndices', maker_index, 'LineWidth', 1.5); hold on
set(curve_5, 'MarkerFaceColor', get(curve_5, 'color'));
title('gisette', 'fontsize', 15);
xlabel('Number of effective passes', 'fontsize', 15);
ylabel('Test Error Rate', 'fontsize', 15);
legend('CG', 'CGVR', 'ACG', 'SCGA', 'ASCG');
box on
grid minor
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%





