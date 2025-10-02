% main.m
clear; clc; close all;

%% 加载数据
data.n_class=2;
dataset='gisette';  

load(['data\',dataset,'\train\sample']);
load(['data\',dataset,'\train\label']);
sample = full(sampleTrain);
label = full(labelTrain);
X_train=sample;  % 数据按行存放
y_train=label;  % 标签按行存放

load(['data\',dataset,'\test\sample']);
load(['data\',dataset,'\test\label']);
sample = full(sampleTest);
label = full(labelTest);
X_test=sample;
y_test=label;



%% 初始化参数
[num_train, dim] = size(X_train); % 数据按行排放，行为样本个数，列为样本空间维度
w0 = normrnd(0,1,dim,1);   % 初始模型参数
max_iter = 50;          % 外循环次数   
lambda = 1/num_train;      % 正则化参数


%%
tic
mini_batch = 2^0;          % 小批量个数
num_of_epoch = floor(num_train / mini_batch);  % 内循环次数   
[w_opt_ascg1, fvalue_ASCG1, Accuracy_test_ASCG1, test_error_ASCG1] = ASCG(X_train, y_train, X_test, y_test, w0, lambda, mini_batch, num_of_epoch, max_iter);
toc


%%
tic
mini_batch = 2^5;          % 小批量个数
num_of_epoch = floor(num_train / mini_batch);  % 内循环次数   
[w_opt_ascg2, fvalue_ASCG2, Accuracy_test_ASCG2, test_error_ASCG2] = ASCG(X_train, y_train, X_test, y_test, w0, lambda, mini_batch, num_of_epoch, max_iter);
toc


%%
tic
mini_batch = floor(sqrt(num_train));          % 小批量个数
num_of_epoch = floor(num_train / mini_batch);  % 内循环次数   
[w_opt_ascg3, fvalue_ASCG3, Accuracy_test_ASCG3, test_error_ASCG3] = ASCG(X_train, y_train, X_test, y_test, w0, lambda, mini_batch, num_of_epoch, max_iter);
toc



%%
tic
mini_batch = 2^8;          % 小批量个数
num_of_epoch = floor(num_train / mini_batch);  % 内循环次数   
[w_opt_ascg4, fvalue_ASCG4, Accuracy_test_ASCG4, test_error_ASCG4] = ASCG(X_train, y_train, X_test, y_test, w0, lambda, mini_batch, num_of_epoch, max_iter);
toc



%%
tic
mini_batch = 2^10;          % 小批量个数
num_of_epoch = floor(num_train / mini_batch);  % 内循环次数   
[w_opt_ascg5, fvalue_ASCG5, Accuracy_test_ASCG5, test_error_ASCG5] = ASCG(X_train, y_train, X_test, y_test, w0, lambda, mini_batch, num_of_epoch, max_iter);
toc






%% Epochas VS the testing accuracy
figure(1)
maker_index=1:5:max_iter;
curve_1=plot(Accuracy_test_ASCG1,'-d','Color',[0/256 148/256 255/256],'MarkerIndices',maker_index,'LineWidth',1.5); hold on
set(curve_1,'MarkerFaceColor',get(curve_1,'color'));
curve_2=plot(Accuracy_test_ASCG2,'-p','Color',[207/256 185/256 158/256],'MarkerIndices',maker_index,'LineWidth',1.5); hold on
set(curve_2,'MarkerFaceColor',get(curve_2,'color'));
curve_3=plot(Accuracy_test_ASCG3,'-o','Color',[0/256 141/256 0/256],'MarkerIndices',maker_index,'LineWidth',1.5); hold on
set(curve_3,'MarkerFaceColor',get(curve_3,'color'));
curve_4=plot(Accuracy_test_ASCG4,'-s','Color',[255/256 140/256 0/256],'MarkerIndices',maker_index,'LineWidth',1.5); hold on
set(curve_4,'MarkerFaceColor',get(curve_4,'color'));
curve_5=plot(Accuracy_test_ASCG5,'-H','Color',[229/256 8/256 106/256],'MarkerIndices',maker_index,'LineWidth',1.5); hold on
set(curve_5,'MarkerFaceColor',get(curve_5,'color'));
title('gisette','fontsize',15);
xlabel('Number of effective passes','fontsize',15);   % epoch
ylabel('Test Accuracy','fontsize',15); 
h=legend('$b=2^{0}$', '$b=2^{5}$', '$b=\sqrt{n}$', '$b=2^{8}$','$b=2^{10}$');
set(h,'Interpreter','latex')
box on
grid minor


%% save the data running by each algorithm
% 保存路径，根据需要进行调整
path = 'C:\Users\lenovo\Desktop\投出去的文章\加速随机共轭梯度法\Plos one\实验\一审补充的实验\running results\';

save([path, 'Accuracy_test_ASCG1'], 'Accuracy_test_ASCG1')
save([path, 'Accuracy_test_ASCG2'], 'Accuracy_test_ASCG2')
save([path, 'Accuracy_test_ASCG3'], 'Accuracy_test_ASCG3')
save([path, 'Accuracy_test_ASCG4'], 'Accuracy_test_ASCG4')
save([path, 'Accuracy_test_ASCG5'], 'Accuracy_test_ASCG5')
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%





