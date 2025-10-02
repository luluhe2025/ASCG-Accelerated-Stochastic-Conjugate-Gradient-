function [w_opt, loss_history, auc_history, test_error_history] = CG(X, y, X_test, y_test, w0, lambda, max_iter)
% FR_CG - Fletcher-Reeves Conjugate Gradient for L2-regularized logistic regression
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
    test_error_history = zeros(max_iter, 1); % ≤‚ ‘ŒÛ≤Ó¬ ¿˙ ∑
    
    % Store convergence history
    loss_history(1) = compute_loss(X, y, w0, lambda);
        
    % º«¬º≤‚ ‘ AUC
    auc_history(1) = compute_auc(X_test, y_test, w0);
    
    test_error_history(1) = compute_test_error(X_test, y_test, w0); 
    
    
    
    % Compute initial gradient
    g_old = full_gradient(X, y, w, lambda);
    p = -g_old;  % Initial search direction
    
    for k = 2:max_iter
        % Line search
        alpha = line_search_fr(X, y, w, p, lambda);
        
        % Update weights
        w = w + alpha * p;
        
        % Compute new gradient
        g_new = full_gradient(X, y, w, lambda);
        
        % Fletcher-Reeves beta
        beta = norm(g_new)^2 / norm(g_old)^2;
        
        % Update search direction
        p = -g_new + beta * p;
        
        % Store convergence history
        loss_history(k) = compute_loss(X, y, w, lambda);
        
        % º«¬º≤‚ ‘ AUC
        auc_history(k) = compute_auc(X_test, y_test, w);
        
        test_error_history(k) = compute_test_error(X_test, y_test, w); 
        
        % Update for next iteration
        g_old = g_new;
    end
    
    w_opt = w;
end

%% Line search for FR-CG (backtracking)
function alpha = line_search_fr(X, y, w, p, lambda)
    alpha = 1;
    rho = 0.1;  % contraction factor
    c = 1e-4;   % sufficient decrease condition
    
    f_old = compute_loss(X, y, w, lambda);
    grad_old = full_gradient(X, y, w, lambda);
    directional_derivative = grad_old' * p;
    
    % Backtracking line search
    max_ls = 20;
    for i = 1:max_ls
        f_new = compute_loss(X, y, w + alpha * p, lambda);
        
        if f_new <= f_old + c * alpha * directional_derivative
            break;
        else
            alpha = alpha * rho;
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

%% ◊”∫Ø ˝£∫º∆À„ AUC  
function auc = compute_auc(X, y, w)
    scores = X * w;
    [~, order] = sort(scores, 'descend');
    y_sorted = y(order);
    pos = sum(y == 1); neg = sum(y == 1);
    rank_pos = find(y_sorted == -1);
    auc = (sum(rank_pos) - pos*(pos+1)/2) / (pos * neg);
end

%% º∆À„≤‚ ‘ŒÛ≤Ó¬ 
function error_rate = compute_test_error(X, y, w)
    scores = X * w;
    pred = sign(scores);
    error_rate = mean(pred ~= y);
end