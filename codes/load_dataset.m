function [DATAChunk,param] = load_dataset(folder,param)
% Build the online or incremental stream from paired feature rows.
    rng('default'); rng(param.seed);
    file = fullfile(folder,[param.db_name '.mat']);
    if ~exist(file,'file')
        error('CenSH:MissingData','Missing %s. See datasets/download.md for the required arrays.',file);
    end
    load(file,'X','T','L');
    X = normalize_rows(double(X));
    T = normalize_rows(double(T));
    L = double(L);
    [n,c] = size(L);
    assert(size(X,1)==n && size(T,1)==n,'X, T and L must have the same row count.');
    assert(c<=param.k,'The center bank must cover all label columns.');

    % Columns: online training size, classes per incremental round,
    % incremental training size and number of new queries per round.
    switch param.db_name
        case 'MIRFLICKR_clip'
            sizes = [2000 4 2000 200];
        case 'IAPRTC12_clip'
            sizes = [2000 40 2000 200];
        case 'NUSWIDE21_clip'
            sizes = [10000 3 9000 300];
        otherwise
            error('CenSH:Dataset','Unknown dataset: %s',param.db_name);
    end
    switch param.setting
        case 1
            param.trainsize = sizes(1);
            param.querysize = 2000;
            param.nchunks = floor((n-param.querysize)/param.trainsize);
            R = randperm(n);
            query = R(1:param.querysize);
            DATAChunk = cell(param.nchunks,1);
            for t = 1:param.nchunks
                rows = (t-1)*param.trainsize+(1:param.trainsize);
                train = R(param.querysize+rows);
                base = R(param.querysize+(1:t*param.trainsize));
                DATAChunk{t} = make_chunk(X,T,train,query,L(train,:),L(base,:),L(query,:));
            end
        case 2
            param.classsize = sizes(2);
            param.trainsize = sizes(3);
            param.querysize = sizes(4);
            param.nchunks = floor(n/(param.trainsize+param.querysize));
            param.nchunks_nc = ceil(c/param.classsize);
            L = L(:,randperm(c));
            DATAChunk = cell(param.nchunks,1);
            used = false(n,1);
            pool = []; query = []; base_labels = []; query_labels = [];
            for t = 1:param.nchunks
                visible = min(t*param.classsize,c);
                if t <= param.nchunks_nc
                    cols = (t-1)*param.classsize+1:visible;
                    ids = find(any(L(:,cols)==1,2) & ~used);
                    R = randperm(numel(ids));
                    new_query = ids(R(1:param.querysize));
                    % A multi-label item may already be in the candidate pool.
                    pool = setdiff([pool;ids],new_query);
                    R = randperm(numel(pool));
                else
                    R = randperm(numel(pool));
                    new_query = pool(R(1:param.querysize));
                    R = R(param.querysize+1:end);
                end
                train = pool(R(1:param.trainsize));
                pool = pool(R(param.trainsize+1:end));
                used([new_query;train]) = true;
                query = [query;new_query];

                % Retain the labels visible when each item first arrived.
                train_labels = L(train,1:visible);
                base_labels = append_labels(base_labels,train_labels);
                query_labels = append_labels(query_labels,L(new_query,1:visible));
                DATAChunk{t} = make_chunk(X,T,train,query,train_labels,base_labels,query_labels);
            end
        otherwise
            error('CenSH:Setting','Choose setting 1 (online) or 2 (incremental).');
    end
end

function labels = append_labels(old,current)
    padding = zeros(size(old,1),size(current,2)-size(old,2));
    labels = [old padding; current];
end

function chunk = make_chunk(X,T,train,query,LTrain,LBase,LTest)
    chunk.XTrain = X(train,:);
    chunk.YTrain = T(train,:);
    chunk.LTrain = LTrain;
    chunk.XTest = X(query,:);
    chunk.YTest = T(query,:);
    chunk.LBase = LBase;
    chunk.LTest = LTest;
end
