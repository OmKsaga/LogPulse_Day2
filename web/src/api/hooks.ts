import { useQuery } from "@tanstack/react-query";
import { getList, getReport, getSingle, NotAvailableError } from "./client";
import type { ListArtifacts, SingleArtifacts } from "./types";
import { useScope } from "../state/scope";

const retry = (count: number, err: unknown) => !(err instanceof NotAvailableError) && count < 2;

export function useList<K extends keyof ListArtifacts>(name: K) {
  const scope = useScope();
  return useQuery({
    queryKey: [scope.mode, scope.source, scope.dataset, name],
    queryFn: () => getList(scope, name),
    retry,
    staleTime: 10_000,
  });
}

export function useSingle<K extends keyof SingleArtifacts>(name: K) {
  const scope = useScope();
  return useQuery({
    queryKey: [scope.mode, scope.source, scope.dataset, name],
    queryFn: () => getSingle(scope, name),
    retry,
    staleTime: 10_000,
  });
}

export function useReport() {
  const scope = useScope();
  return useQuery({
    queryKey: [scope.mode, scope.source, scope.dataset, "report"],
    queryFn: () => getReport(scope),
    retry,
  });
}
