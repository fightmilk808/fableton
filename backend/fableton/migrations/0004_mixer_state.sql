create table mixer_state (
    id integer primary key check (id = 1),
    state text not null
);
