function [w_opt, loss_history, auc_history, test_error_history] = ACG(X, y, X_test, y_test, w0, lambda, max_iter)
% ACG - Accelerated Conjugate Gradient Algorithm
% Based on the paper: "Acceleration of conjugate gradient algorithms for unconstrained optimization"
% X: N x d training data
% y: N x 1 labels in {-1, +1}
% X_test: test data
% y_test: test labels
% w0: initial weight vector
% lambda: regularization parameter
% max_iter: maximum number of iterations

    w = w0;
    loss_history = zeros(max_iter, 1);
    auc_history = zeros(max_iter, 1);
    test_error_history = zeros(max_iter, 1); % ²âÊÔÎó²îÂÊÀúÊ·
    
    % Store convergence history
    loss_history(1) = compute_loss(X, y, w0, lambda);
        
    % ¼ÇÂ¼²âÊÔ AUC
    auc_history(1) = compute_auc(X_test, y_test, w0);
    
    test_error_history(1) = compute_test_error(X_test, y_test, w0); 
    
    
    
    % Compute initial gradient
    g_prev = full_gradient(X, y, w, lambda);
    d_prev = -g_prev;  % Initial search direction
    
    % Wolfe line search parameters
    rho = 0.0001;
    sigma = 0.9;
    
    for k = 2:max_iter
        % Wolfe line search (Algorithm step 3)
        alpha = wolfe_line_search(X, y, w, d_prev, lambda, rho, sigma);
        
        % Compute intermediate point z = w + alpha * d_prev (Algorithm step 4)
        z = w + alpha * d_prev;
        g_z = full_gradient(X, y, z, lambda);
        y_k = g_prev - g_z;
        
        % Compute acceleration parameters (Algorithm step 5)
        a_k = alpha * (g_prev' * d_prev);
        b_k = -alpha * (y_k' * d_prev);
        
        % calculation of the next point x
        if b_k ~= 0
            eta_k = -a_k / b_k;
            w_new =  w + eta_k * alpha .* d_prev;
        else
            w_new =  w + alpha .* d_prev;
        end
        
        % Compute new gradient and function values
        g_new = full_gradient(X, y, w_new, lambda);
        f_new = compute_loss(X, y, w_new, lambda);
        
        % Compute conjugate gradient parameter beta (FR formula)
        y_k = g_new - g_prev;
        s_k = w_new - w;
        
        % Fletcher-Reeves beta
        beta = norm(g_new)^2 / norm(g_prev)^2;
        
        % Update search direction (Algorithm step 8)
        d_new = -g_new + beta * d_prev;
        
        % Restart criterion (Algorithm step 9)
        if norm(g_new' * g_prev) > 0.2 * norm(g_new)^2
            d_new = -g_new;
        end
        
        % Store convergence history
        loss_history(k) = f_new;
        
        % ¼ÇÂ¼²âÊÔ AUC
        auc_history(k) = compute_auc(X_test, y_test, w_new);
        
        test_error_history(k) = compute_test_error(X_test, y_test, w_new); 
        
        % Update for next iteration
        w = w_new;
        g_prev = g_new;
        d_prev = d_new;
        
    end
    w_opt = w;
end

%% Wolfe line search implementation
function alpha = wolfe_line_search(X, y, w, d, lambda, rho, sigma)
    % Implementation of Wolfe line search conditions
    alpha = 1.0;
    alpha_min = 1e-10;
    alpha_max = 1e10;
    max_ls = 20;
    
    f_current = compute_loss(X, y, w, lambda);
    g_current = full_gradient(X, y, w, lambda);
    initial_slope = g_current' * d;
    
    if initial_slope >= 0
        alpha = 0;
        return;
    end
    
    for i = 1:max_ls
        w_trial = w + alpha * d;
        f_trial = compute_loss(X, y, w_trial, lambda);
        g_trial = full_gradient(X, y, w_trial, lambda);
        
        % Check first Wolfe condition (sufficient decrease)
        if f_trial > f_current + rho * alpha * initial_slope
            % Reduce step size
            alpha_max = alpha;
            alpha = 0.5 * (alpha_min + alpha_max);
            continue;
        end
        
        % Check second Wolfe condition (curvature condition)
        current_slope = g_trial' * d;
        if current_slope < sigma * initial_slope
            % Increase step size
            alpha_min = alpha;
            if alpha_max < 1e9
                alpha = 0.5 * (alpha_min + alpha_max);
            else
                alpha = 2 * alpha;
            end
        else
            % Both conditions satisfied
            break;
        end
        
        % Ensure alpha stays within reasonable bounds
        alpha = max(alpha_min, min(alpha, alpha_max));
        
        if alpha_max - alpha_min < 1e-10
            break;
        end
    end
end

%% Full gradient calculation
function grad = full_gradient(X, y, w, lambda)
    N = size(X, 1);
    z = X * w;
    sig = 1 ./ (1 + exp(-y .* z));
    grad = (1/N) * (X' * ((sig - 1) .* y)) + lambda .* w;
end

%% Loss function calculation
function loss = compute_loss(X, y, w, lambda)
    N = size(X, 1);
    z = X * w;
    loss = (1/N) * sum(log(1 + exp(-y .* z))) + 0.5 * lambda * norm(w)^2;
end

%% ×Óº¯Êý£º¼ÆËã AUC  
function auc = compute_auc(X, y, w)
    scores = X * w;
    [~, order] = sort(scores, 'descend');
    y_sorted = y(order);
    pos = sum(y == 1); neg = sum(y == 1);
    rank_pos = find(y_sorted == -1);
    auc = (sum(rank_pos) - pos*(pos+1)/2) / (pos * neg);
end

%% ¼ÆËã²âÊÔÎó²îÂÊ
function error_rate = compute_test_error(X, y, w)
    scores = X * w;
    pred = sign(scores);
    error_rate = mean(pred ~= y);
end