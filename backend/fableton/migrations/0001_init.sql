create table tracks (
    id integer primary key autoincrement,
    content_hash text not null unique,
    path text not null,
    title text not null,
    artist text,
    duration_s real,
    bpm real,
    key_name text,
    camelot text,
    first_downbeat_s real,
    beat_grid text,
    phrase_s text,
    peaks_path text,
    stems_dir text,
    stems_state text not null default 'none'
        check (stems_state in ('none','queued','running','ready','failed')),
    analysis_state text not null default 'none'
        check (analysis_state in ('none','queued','running','ready','failed')),
    source text not null default 'folder'
        check (source in ('folder','link','live')),
    source_ref text,
    error text,
    missing integer not null default 0,
    created_at text not null default (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    updated_at text not null default (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
create index tracks_path on tracks(path);
create index tracks_camelot on tracks(camelot);

create table jobs (
    id integer primary key autoincrement,
    kind text not null check (kind in ('analyze','separate','download')),
    track_id integer references tracks(id) on delete cascade,
    payload text,
    state text not null default 'queued'
        check (state in ('queued','running','done','failed')),
    progress real not null default 0,
    error text,
    created_at text not null default (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    updated_at text not null default (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
create index jobs_state on jobs(state);

create table watched_folders (
    id integer primary key autoincrement,
    path text not null unique
);

create table slots (
    deck integer not null check (deck between 0 and 7),
    scene integer not null check (scene between 0 and 7),
    track_id integer not null references tracks(id) on delete cascade,
    phrase_index integer not null default 0,
    pitch integer not null default 0,
    state text not null default 'ok' check (state in ('ok','failed')),
    primary key (deck, scene)
);

