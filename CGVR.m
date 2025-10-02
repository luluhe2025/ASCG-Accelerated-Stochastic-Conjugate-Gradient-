function [w_opt, loss_history, auc_history, test_error_history] = CGVR(X, y, X_test, y_test, w0, lambda, mini_batch, num_of_epoch, max_iter, num_train)
% CGVR for L2-regularized logistic regression
% X: N x d, y: N x 1 in {-1, +1}
% lambda: regularization parameter
% m: inner loop iterations
% max_iter: outer loop iterations

    w = w0;
    loss_history = zeros(max_iter, 1);
    auc_history = zeros(max_iter, 1);
    test_error_history = zeros(max_iter, 1); % 测试误差率历史
    
    % Store convergence history
    loss_history(1) = compute_loss(X, y, w0, lambda);
        
    % 记录测试 AUC
    auc_history(1) = compute_auc(X_test, y_test, w0);
    
    test_error_history(1) = compute_test_error(X_test, y_test, w0); 
    
   

    c1 = 1e-4;
    c2 = 0.1;
    
    hk = full_gradient(X, y, w0, lambda);
    
    alpha = 1;

    for k = 2:max_iter
        
        x0 = w;
        
        % Full gradient
        grad_full = full_gradient(X, y, x0, lambda);
        
        g0 = hk;
        p = -g0;

        for t = 1:num_of_epoch
            % Mini-batch (random sample)
            idx = randperm(num_train, mini_batch);
            Xb = X(idx, :);
            yb = y(idx);

            % 计算 mini-batch 梯度
%             g = full_gradient(Xb, yb, w, lambda) - full_gradient(Xb, yb, x0, lambda) + grad_full;

            % 线性搜索步长 α
%             alpha = line_search_cgvr(Xb, yb, w, p, lambda, c1, c2);
            alpha = CGVR_Wolfe_line_search(Xb, yb, w, lambda, x0, alpha, p, g0, grad_full, c1, c2);

            % 更新
            w = w + alpha * p;

            % 计算 beta (Fletcher-Reeves)
            g_new = full_gradient(Xb, yb, w, lambda) - full_gradient(Xb, yb, x0, lambda) + grad_full;
            
%             beta = norm(g_new)^2 / norm(g0)^2;
            beta = max(0, g_new' * (g_new - g0) / (g0' * g0));
            
            p = -g_new + beta * p;
            
            g0 = g_new;
        end
        
        hk = g_new;

        % 记录目标函数值
        loss_history(k) = compute_loss(X, y, w, lambda);

        % 记录测试 AUC
        auc_history(k) = compute_auc(X_test, y_test, w);
        
        test_error_history(k) = compute_test_error(X_test, y_test, w); 
        
    end
    w_opt = w;
end

%% 子函数：计算完整梯度
function grad = full_gradient(X, y, w, lambda)
    N = size(X, 1);
    z = X * w;
    sig = 1 ./ (1 + exp(-y .* z));
    grad = (1/N) * (X' * ((sig - 1) .* y)) + lambda .* w;
end

%% 子函数：计算损失
function loss = compute_loss(X, y, w, lambda)
    N = size(X, 1);
    z = X * w;
    loss = (1/N) * sum(log(1 + exp(-y .* z))) + 0.5 * lambda * norm(w)^2;
end

%% 子函数：计算 AUC  
function auc = compute_auc(X, y, w)
    scores = X * w;
    [~, order] = sort(scores, 'descend');
    y_sorted = y(order);
    pos = sum(y == 1); neg = sum(y == 1);
    rank_pos = find(y_sorted == -1);
    auc = (sum(rank_pos) - pos*(pos+1)/2) / (pos * neg);
end

%% 计算测试误差率
function error_rate = compute_test_error(X, y, w)
    scores = X * w;
    pred = sign(scores);
    error_rate = mean(pred ~= y);
end

%% 子函数：线性搜索（强 Wolfe 条件）
function alpha = line_search_cgvr(X, y, w, p, lambda, c1, c2)
    alpha = 1;
    max_ls = 10;
    for i = 1:max_ls
        f_new = compute_loss(X, y, w + alpha * p, lambda);
        f_old = compute_loss(X, y, w, lambda);
        grad_old = full_gradient(X, y, w, lambda);
        phi_prime = grad_old' * p;

        if f_new > f_old + c1 * alpha * phi_prime
            alpha = alpha * 0.5;
        else
            grad_new = full_gradient(X, y, w + alpha * p, lambda);
            if abs(grad_new' * p) <= -c2 * phi_prime
                break;
            else
                alpha = alpha * 1.2;
            end
        end
    end
end

function alpha_new = CGVR_Wolfe_line_search(X, y, x, lambda, xx, alpha, dk, gk, fullgrad, c1, c2)

% 来自于：Wolfe准则(数学原理及MATLAB实现)——最优化建模、算法与理论(网页收藏夹：算法程序)

a = 0;
b = Inf;
            
f1 = compute_loss(X, y, x, lambda);

df1 = gk' * dk;

x_new = x + alpha .* dk;
f = compute_loss(X, y, x_new, lambda);

k = 1;
while true
    
    while f > f1 + c1 * alpha * df1 
        b = alpha;
        alpha = (a + b) / 2;
    
        x_new = x + alpha .* dk;
        f = compute_loss(X, y, x_new, lambda);
       
    end
    
    gk_new = full_gradient(X, y, x_new, lambda) - full_gradient(X, y, xx, lambda) + fullgrad;
    df = gk_new' * dk;

    if abs(df)<= -c2 * df1 || k >= 10
        alpha_new = alpha; break 
    else
        a = alpha;
        alpha = min(2 * alpha, (a + b) / 2);
        
        x_new = x + alpha .* dk;
        f = compute_loss(X, y, x_new, lambda);
    end
    
     k = k + 1;
 
end
end