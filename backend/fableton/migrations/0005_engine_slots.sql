-- The audio engine's own grid. `slots` stays Live's: what Live holds clips for.
-- The engine's grid starts as a copy of Live's, made once, here.
create table engine_slots (
    deck integer not null check (deck between 0 and 7),
    scene integer not null check (scene between 0 and 7),
    track_id integer not null references tracks(id) on delete cascade,
    phrase_index integer not null default 0,
    pitch integer not null default 0,
    state text not null default 'ok' check (state in ('ok','failed')),
    stems_loaded integer not null default 4,
    bars integer not null default 8,
    primary key (deck, scene)
);
insert into engine_slots (deck, scene, track_id, phrase_index, pitch, state, stems_loaded, bars)
    select deck, scene, track_id, phrase_index, pitch, state, stems_loaded, bars from slots;
