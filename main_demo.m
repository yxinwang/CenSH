% CenSH: Center-Structured Hashing for Non-Exemplar Incremental Cross-Modal Retrieval
% Put the three arrays X, T and L in datasets/<db_name>.mat (see datasets/download.md).
root = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(root,'codes')));

param = struct;
param.db_name = 'MIRFLICKR_clip';  % MIRFLICKR_clip, IAPRTC12_clip, NUSWIDE21_clip
param.setting = 2;                 % 1 = online, 2 = incremental
param.loopnbits = 16;              % use [16 32 64 128] to run all lengths
param.k = 256;                     % center-bank capacity
param.seed = 0;
param.top_N = 0;                   % MAP over the full gallery

[DATAChunk,param] = load_dataset(fullfile(root,'datasets'),param);
result_dir = fullfile(root,'results');
if ~exist(result_dir,'dir')
    mkdir(result_dir);
end

for nbits = param.loopnbits
    param.nbits = nbits;
    fprintf('\nCenSH | %s | setting %d | %d bits\n',param.db_name,param.setting,nbits);
    [eva,HCenter] = evaluate_CenSH(DATAChunk,param);
    scores = cellfun(@(s) [s.Image_VS_Text_MAP s.Text_VS_Image_MAP],eva,'UniformOutput',false);
    scores = vertcat(scores{:});
    fprintf('Last round   I2T %.4f  T2I %.4f\n',scores(end,:));
    fprintf('Round mean   I2T %.4f  T2I %.4f\n',mean(scores,1));
    filename = sprintf('CenSH_%s_setting%d_%dbits_k%d.mat',param.db_name,param.setting,nbits,param.k);
    save(fullfile(result_dir,filename),'param','eva','scores','HCenter');
end
