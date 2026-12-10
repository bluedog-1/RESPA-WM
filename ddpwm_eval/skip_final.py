def install():
    import plan

    def perform_planning(workspace):
        initial_actions = workspace.gt_actions if workspace.debug_dset_init else None
        workspace.planner.plan(obs_0=workspace.obs_0, obs_g=workspace.obs_g, actions=initial_actions)
        print("Planning complete; final replay skipped.", flush=True)

    plan.PlanWorkspace.perform_planning = perform_planning
