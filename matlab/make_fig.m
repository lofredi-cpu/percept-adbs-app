function make_fig(folder)
% MAKE_FIG  Erzeugt optionale .fig-Dateien aus den *_plotdata.mat im Abbildungsordner.
%   make_fig('...\derivatives\percept-report\sub-001\ses-12MFU\figures')
if nargin < 1, folder = uigetdir(pwd, 'Abbildungsordner wählen'); end
files = dir(fullfile(folder, '*_plotdata.mat'));
for k = 1:numel(files)
    s = load(fullfile(folder, files(k).name)); pd = s.plotdata;
    f = figure('Visible', 'off', 'Color', 'w');
    panels = fieldnames(pd); n = numel(panels);
    for i = 1:n
        subplot(1, n, i); hold on; p = pd.(panels{i});
        if ~isstruct(p), continue; end
        names = fieldnames(p);
        if isfield(p, 'f')                       % Ramping: f + mA_x_y
            cols = parula(numel(names));
            for j = 1:numel(names)
                if startsWith(names{j}, 'mA_'), semilogy(p.f, p.(names{j}), 'Color', cols(j, :), 'DisplayName', strrep(names{j}(4:end), '_', '.')); end
            end
        else                                     % Konditionen: Unterstrukturen mit f/p
            for j = 1:numel(names)
                q = p.(names{j}); if isstruct(q) && isfield(q, 'f'), semilogy(q.f, q.p, 'DisplayName', names{j}); end
            end
        end
        set(gca, 'YScale', 'log'); xlabel('Hz'); title(strrep(panels{i}, '_', ' ')); legend('show', 'Location', 'best');
    end
    savefig(f, fullfile(folder, strrep(files(k).name, '_plotdata.mat', '.fig'))); close(f);
end
fprintf('%d .fig-Dateien erstellt.\n', numel(files));
end
